"""The split voice chain: the model-free server behind the same client.

``python -m haru_mlx.chain`` listens on the socket the Swift client already
knows and answers it with *workers* instead of an end-to-end speech model:

    utterance  ->  ASR worker   (Pi 5, :8086, vosk de-0.21)
    text       ->  brain         (gate :8091 -> jetson:bonsai-9b, metered)
    answer     ->  TTS worker    (Pi 5, :8085, tiny-voca-de)  -> frames

Decision record: fluxibri_core/docs/decisions.md, "the voice chain splits"
(2026-12-01). Measured round trip of the parts: ear 0.78 s, brain 1.60 s,
mouth 0.11 s — 2.5 s end to end, every hop its own failure domain.

The client keeps everything it earned: the turn machine, the noise floors,
the word gate, the walkie-talkie endpointing. What it hears back is paced
frames at 48 kHz, which is all ``Message.frame`` ever promised.

Environment (defaults are the household as installed 2026-12-01):

    CHAIN_SOCKET         path of the unix socket   ($TMPDIR/voice.sock;
                         legacy name: HARU_SOCKET)
    GATE_URL             powergate base URL        (empty = standalone)
    GATE_MODEL           voice alias in the gate   (voice:chain; legacy:
                         HARU_GATE_MODEL)
    CHAIN_ASR            local | pi                (local: Parakeet on this
                         Mac's GPU, the Pi Vosk stays the per-turn fallback)
    ASR_URL              remote ASR worker         (http://192.168.1.14:8086/asr)
    TTS_URL              TTS worker                (http://192.168.1.14:8085/tts)
    CHAT_URL             chat endpoint             (http://127.0.0.1:8091/v1/chat/completions)
    CHAIN_MODEL          model routed by the gate  (jetson:bonsai-9b)
    CHAIN_VOICE          DE-F | DE-M               (DE-F)
    CHAIN_PERSONA        system prompt override    (Günther, short)
"""

from __future__ import annotations

import array
import io
import json
import logging
import os
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import wave

from .gate import Grant

logger = logging.getLogger("haru_mlx.chain")

FRAME_SAMPLES = 4800            # 100 ms at 48 kHz, what the client's clock wants
STEP_MS = 100.0
SEND_PACE = 0.025               # frames leave at 4x realtime: buffer-friendly
IN_RATE = 48000                 # the client speaks 48 kHz float32
ASR_RATE = 16000                # what Vosk wants to hear

AUDIO, START, PREPARE, UTTERANCE = 0x01, 0x02, 0x03, 0x04
HELLO, FRAME, TEXT, ASSETS, ERROR, READY, TRANSCRIPT, GRANT_MSG = 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17

PERSONA = os.environ.get("CHAIN_PERSONA") or (
    "Du bist Günther, der Assistent des Hauses. Antworte auf Deutsch, "
    "mündlich und in ein bis zwei kurzen Sätzen."
)


class WorkerError(Exception):
    pass


def post_bytes(url: str, body: bytes, ctype: str, timeout: float) -> bytes:
    request = urllib.request.Request(url, data=body, headers={"content-type": ctype})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def post_json(url: str, payload: dict, timeout: float) -> dict:
    body = json.dumps(payload).encode("utf-8")
    raw = post_bytes(url, body, "application/json", timeout)
    return json.loads(raw or b"{}")


def pcm16_from_float32(raw: bytes) -> bytes:
    """Client audio (float32 mono) to the int16 both workers understand."""
    samples = array.array("f")
    samples.frombytes(raw[: len(raw) - len(raw) % 4])
    out = array.array("h")
    for value in samples:
        if value > 1.0:
            value = 1.0
        elif value < -1.0:
            value = -1.0
        out.append(int(value * 32767.0))
    return out.tobytes()


def wav_bytes(pcm: bytes, rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm)
    return buffer.getvalue()


def wav_pcm16(raw: bytes) -> tuple[bytes, int]:
    with wave.open(io.BytesIO(raw), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise WorkerError("TTS returned %dch/%d-bit, expected mono 16-bit"
                              % (handle.getnchannels(), handle.getsampwidth() * 8))
        return handle.readframes(handle.getnframes()), handle.getframerate()


def downsample_int16(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Boxcar decimation, integer ratio exact (48k -> 16k = average of 3).

    Vosk answers an honest 48k feed with silence (measured 2026-12-01:
    same clip, 24k -> text, 48k -> ""); its native 16 kHz works best, so
    the client's audio is brought down to what the ear was trained on.
    """
    if src_rate % dst_rate:
        raise WorkerError("boxcar needs an integer ratio, got %d -> %d" % (src_rate, dst_rate))
    step = src_rate // dst_rate
    src = array.array("h")
    src.frombytes(pcm)
    out = array.array("h")
    for start in range(0, len(src) - step + 1, step):
        total = 0
        for offset in range(step):
            total += src[start + offset]
        out.append(total // step)
    return out.tobytes()


def resample_to_48k(pcm: bytes, rate: int) -> bytes:
    """Linear interpolation, good enough for speech and free of dependencies."""
    if rate == IN_RATE:
        return pcm
    src = array.array("h")
    src.frombytes(pcm)
    # position walks the SOURCE (seconds x src rate), never the destination:
    # an inverted factor once made every second half of an answer pure DC
    count = int(len(src) * IN_RATE / rate)
    dst = array.array("f")
    for index in range(count):
        position = index * rate / IN_RATE
        left = min(int(position), len(src) - 1)
        right = min(left + 1, len(src) - 1)
        weight = position - left
        dst.append((src[left] * (1.0 - weight) + src[right] * weight) / 32767.0)
    return dst.tobytes()


class LocalEar:
    """Parakeet on this machine's GPU, in the worker process native.py used.

    The protocol is the worker's own: u32 LE byte length, then that many
    float32 mono samples at 48 kHz, and one JSON line back. The deadline is
    the 2026-12-01 lesson (ASR deadline, not nurse): a starving worker is
    killed, the turn falls back to the Pi, the conversation lives.
    """

    LOAD_SECONDS = 60.0         # model load + warm-up before {"ok": true}

    def __init__(self, timeout: float = 10.0):
        self.timeout = timeout
        self.proc = None
        self.dead = False

    def _line(self, seconds: float) -> dict | None:
        answer = {}

        def read():
            try:
                line = self.proc.stdout.readline()
                answer["obj"] = json.loads(line) if line else None
            except (ValueError, OSError):
                answer["obj"] = None

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        reader.join(seconds)
        if reader.is_alive():
            return None          # caller kills: the read thread dies with the pipe
        return answer.get("obj")

    def _ensure(self) -> bool:
        if self.dead:
            return False
        if self.proc is not None and self.proc.poll() is None:
            return True
        try:
            self.proc = subprocess.Popen(
                [sys.executable, "-m", "haru_mlx.asr_worker"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        except OSError as error:
            logger.warning("local ear cannot start (%r); using the Pi", error)
            self.dead = True
            return False
        if self._line(self.LOAD_SECONDS) is None:
            logger.warning("local ear did not load in %.0f s; using the Pi",
                           self.LOAD_SECONDS)
            self._kill()
            self.dead = True
            return False
        return True

    def _kill(self) -> None:
        if self.proc is not None:
            try:
                self.proc.kill()
            except OSError:
                pass
            self.proc = None

    def transcribe(self, float_bytes: bytes) -> str | None:
        """None means: no words from this ear this turn — caller decides."""
        if not self._ensure():
            return None
        try:
            self.proc.stdin.write(struct.pack("<I", len(float_bytes)) + float_bytes)
            self.proc.stdin.flush()
        except OSError:
            self._kill()
            return self.transcribe(float_bytes) if not self.dead else None
        obj = self._line(self.timeout)
        if obj is None:
            logger.warning("local ear exceeded %.0fs: killed, turn goes to the Pi",
                           self.timeout)
            self._kill()
            return None
        return (obj.get("text") or "").strip()


class ChainServer:
    """One client at a time, like the model server was."""

    def __init__(self, path: str):
        self.path = path
        # placement follows measurement, not wish (docs/decisions.md, 2026-12-01):
        # the Mac's GPU wins the ear when it is actually free; while it is
        # swap-bound the Pi ear is equal or better, and the fallback covers
        # both worlds without a config change mid-conversation.
        self.asr_mode = os.environ.get("CHAIN_ASR", "local").strip().lower()
        self.ear = LocalEar()
        self.asr_url = os.environ.get("ASR_URL", "http://192.168.1.14:8086/asr")
        self.tts_url = os.environ.get("TTS_URL", "http://192.168.1.14:8085/tts")
        self.chat_url = os.environ.get("CHAT_URL", "http://127.0.0.1:8091/v1/chat/completions")
        self.model = os.environ.get("CHAIN_MODEL", "jetson:bonsai-9b")
        self.voice = os.environ.get("CHAIN_VOICE", "DE-F")
        self.lock = __import__("threading").Lock()

    # -- framing ----------------------------------------------------------
    def send(self, conn: socket.socket, kind: int, payload: bytes) -> None:
        header = struct.pack("<BI", kind, len(payload))
        with self.lock:
            conn.sendall(header + payload)

    def send_json(self, conn, kind, obj) -> None:
        self.send(conn, kind, json.dumps(obj).encode("utf-8"))

    @staticmethod
    def _recv_exact(conn: socket.socket, count: int) -> bytes:
        chunks = []
        while count:
            data = conn.recv(count)
            if not data:
                raise ConnectionError("client closed")
            chunks.append(data)
            count -= len(data)
        return b"".join(chunks)

    def read_message(self, conn) -> tuple[int, bytes] | None:
        try:
            header = self._recv_exact(conn, 5)
        except ConnectionError:
            return None
        kind, length = struct.unpack("<BI", header)
        return kind, self._recv_exact(conn, length)

    # -- the session ------------------------------------------------------
    def serve_client(self, conn: socket.socket) -> None:
        self.send_json(conn, ASSETS, {})
        kind, payload = self.read_message(conn) or (0, b"")
        if kind != START:
            logger.warning("expected start, got 0x%02x", kind)
            return
        logger.info("start: %s", payload[:120])

        grant = Grant.from_env()
        if grant is not None:
            ok, reason = grant.start()
            if not ok:
                self.send_json(conn, GRANT_MSG, {"state": "refused", "reason": reason})
                self.send_json(conn, ERROR, {"reason": "power",
                                             "message": "Die Sonne reicht gerade nicht."})
                return
            self.send_json(conn, GRANT_MSG, {"state": "granted",
                                             "seconds_left": grant.seconds_left})
        self.send_json(conn, HELLO, {"frame_samples": FRAME_SAMPLES, "step_ms": STEP_MS})

        while True:
            message = self.read_message(conn)
            if message is None:
                break
            kind, payload = message
            if kind == UTTERANCE:
                if not self.handle_utterance(conn, payload, grant):
                    break
            elif kind == AUDIO:
                pass                       # the client's turn machine owns VAD
            elif kind == ERROR:
                break

        if grant is not None:
            grant.end()
        logger.info("session ended")

    def handle_utterance(self, conn, raw: bytes, grant) -> bool:
        """Ear -> brain -> mouth, one turn. False ends the session."""
        if grant is not None:
            ok, reason = grant.renew()
            if not ok:
                self.send_json(conn, GRANT_MSG, {"state": "revoked", "reason": reason})
                self.send_json(conn, ERROR, {"reason": "power",
                                             "message": "Die Sonne reicht nicht mehr. Wir sprechen bald weiter."})
                return False
            self.send_json(conn, GRANT_MSG, {"state": "granted",
                                             "seconds_left": grant.seconds_left})

        t0 = time.monotonic()
        try:
            heard = self.hear(raw)
        except (OSError, ValueError, WorkerError) as error:
            logger.warning("asr failed: %r", error)
            self.send_json(conn, ERROR, {"reason": "asr", "message": "Ich habe dich nicht verstanden."})
            return True
        if not heard:
            # the word gate: noise earns silence — but say so, a silent
            # swallow here once hid a rate bug for a whole session
            logger.info("turn dropped: worker heard no words (%.2fs, %d KB)",
                        time.monotonic() - t0, len(raw) // 1024)
            return True
        self.send(conn, TRANSCRIPT, heard.encode("utf-8"))
        t_asr = time.monotonic() - t0

        t1 = time.monotonic()
        try:
            answer = self.think(heard)
        except (OSError, ValueError) as error:
            logger.warning("brain failed: %r", error)
            self.send_json(conn, ERROR, {"reason": "brain", "message": "Der Kopf ist gerade nicht zu erreichen."})
            return True
        if not answer:
            return True
        self.send(conn, TEXT, answer.encode("utf-8"))
        t_llm = time.monotonic() - t1

        t2 = time.monotonic()
        try:
            self.speak(conn, answer)
        except (OSError, ValueError, WorkerError) as error:
            logger.warning("tts failed: %r", error)
        logger.info("turn: asr %.2fs brain %.2fs tts %.2fs",
                    t_asr, t_llm, time.monotonic() - t2)
        return True

    # -- workers ----------------------------------------------------------
    def hear(self, raw: bytes) -> str:
        if self.asr_mode == "local":
            text = self.ear.transcribe(raw)   # the worker eats 48k float directly
            if text is not None:
                return text
            # None: starved or absent — the Pi ear still answers this turn
        pcm = downsample_int16(pcm16_from_float32(raw), IN_RATE, ASR_RATE)
        body = post_bytes(self.asr_url, wav_bytes(pcm, ASR_RATE), "audio/wav", 20.0)
        return json.loads(body or b"{}").get("text", "").strip()

    def think(self, heard: str) -> str:
        body = post_json(self.chat_url, {
            "model": self.model,
            "messages": [{"role": "system", "content": PERSONA},
                         {"role": "user", "content": heard}],
            "max_tokens": int(os.environ.get("CHAIN_MAX_TOKENS", "160")),
        }, 90.0)
        message = (body.get("choices") or [{}])[0].get("message") or {}
        return (message.get("content") or "").strip()

    def speak(self, conn, text: str) -> None:
        raw = post_bytes(self.tts_url, json.dumps({"text": text, "voice": self.voice}).encode(),
                         "application/json", 30.0)
        pcm, rate = wav_pcm16(raw)
        float_bytes = resample_to_48k(pcm, rate)
        index = 0
        stride = FRAME_SAMPLES * 4
        for offset in range(0, len(float_bytes), stride):
            chunk = float_bytes[offset:offset + stride]
            self.send(conn, FRAME, struct.pack("<If", index, STEP_MS) + chunk)
            index += 1
            time.sleep(SEND_PACE)


def serve_forever(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(path)
    listener.listen(1)
    server = ChainServer(path)
    logger.info("chain listening on %s (brain %s via %s)", path, server.model, server.chat_url)
    while True:
        conn, _ = listener.accept()
        with conn:
            try:
                server.serve_client(conn)
            except OSError as error:
                logger.warning("client dropped: %r", error)


def main() -> None:
    level = logging.DEBUG if os.environ.get("CHAIN_VERBOSE") else logging.INFO
    logging.basicConfig(level=level, stream=sys.stderr,
                        format="chain %(asctime)s %(levelname)s %(message)s")
    path = os.environ.get("CHAIN_SOCKET") or os.environ.get("HARU_SOCKET") or \
        os.path.join(os.environ.get("TMPDIR", "/tmp"), "voice.sock")
    serve_forever(path)


if __name__ == "__main__":
    main()
