"""Local socket server for native clients that do their own audio I/O (the macOS app).

    python -m haru_mlx.haru_server [--socket PATH]

The client owns the microphone and the speakers; this process runs the model.
One client at a time, over a Unix socket on the same machine, so the transport
adds well under a millisecond and needs no jitter buffer. A message is a type
byte, a little-endian u32 payload length, then the payload:

    server -> client
        0x13 ASSETS   JSON, on connect: card templates ("templates"), example
                      cards ("presets"), default voice files ("voices"),
                      "languages", "default_language", "step_ms", "precision",
                      "model"
        0x10 HELLO    JSON: sample_rate, frame_samples, step_ms
        0x11 FRAME    u32 frame index, f32 step ms, float32 mono PCM at 48 kHz
        0x12 TEXT     UTF-8 text of the model
        0x14 ERROR    JSON: message
        0x15 READY    JSON: seq (the PREPARE it answers, from 1), ok, message
        0x16 TRANSCRIPT  UTF-8 text: the user's last utterance, transcribed by
                      a local ASR model on a side thread
        0x17 GRANT      JSON, at voice-session milestones (gate mode only):
                      {state: granted|refused|revoked, seconds_left, reason,
                      model} — what the power gate decided, shown as it happens
    client -> server
        0x03 PREPARE  JSON, any number before START: the same fields as START
        0x02 START    JSON, once: any of "card" + "language" (rendered with the
                      templates) or "system_prompt", "reference_path" (an audio
                      file on this machine), "guidance_scale", "speak_first";
                      missing fields use the server's defaults
        0x01 AUDIO    float32 mono PCM at 48 kHz, any length
        0x04 UTTERANCE  float32 mono PCM at 48 kHz of the user's just-finished
                      turn; the server transcribes it (parakeet-tdt-0.6b),
                      sends 0x16, and ignores audio shorter than 0.3 s

PREPARE runs the prompt of that request in the background (a newer PREPARE
replaces an older one) and answers READY. START with the same request as the
last PREPARE then answers at once; otherwise the server runs the prompt first.
After that the server sends HELLO and model frame 0, and from then on model
frame ``k + 1`` as soon as the client's user frame ``k`` is complete. When to
play a frame (the start, slack for a late step, catching up) is the client's
job.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import faulthandler
import logging
import os
import struct
import signal
import subprocess
import sys
import tempfile
import threading
import time
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from .audio import load_audio, prepare_reference
from .backends import LocalBackend, SessionSettings
from .gate import Grant
from .frames import Frame
from .hub import DEFAULT_REPO
from .prompt import card_templates, render_card

logger = logging.getLogger("haru_mlx.haru_server")

CLIENT_SAMPLE_RATE = 48_000
AUDIO, START, PREPARE, UTTERANCE = 0x01, 0x02, 0x03, 0x04
HELLO, FRAME, TEXT, ASSETS, ERROR, READY, TRANSCRIPT, GRANT = 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17
REFERENCE_MIN_SECONDS = 3.0
PRESET_LABELS = {"chat": "Default"}
# What the model "says" when the power gate takes the session back. The
# goodbye is spoken (TEXT + a client that voices it), never a dead mic.
GATE_FAREWELL = "Die Sonne reicht nicht mehr \u2013 ich muss aufh\u00f6ren. Bis bald!"
STEP_ALLOWANCE_SECONDS = 0.003  # encoding the last audio block of a frame, on top of the step
# By default the user's turn must be at least this long before we bother the
# ASR model (shorter chunks are clipped noise or speech onsets that confuse it).
UTTERANCE_MIN_SECONDS = 0.3
UTTERANCE_MAX_SECONDS = 15.0  # a turn longer than this is trimmed to its tail
# How long one transcription may take before the conversation moves on.
# The worker waits on the GPU by design (QoS utility, it yields to the live
# model) — so "yields" can mean "waits for as long as the model streams".
# Measured 2026-12-01: warm worker answered in 0.1 s idle but never answered
# inside a live, memory-thrashing session, and the unbounded readline froze
# the transcript lane forever (one late transcript is fine; silence is not).
ASR_ANSWER_TIMEOUT_SECONDS = 10.0
TURN_LEAD_SECONDS = 2.0  # silence fed ahead of a confirmed turn; measured
# 2026-12-01: without lead silence the model answers silence, with 0-1 s it
# drifts into podcast openings, with 2 s it answers in character (twice)
# Parakeet's preprocessor expects 16 kHz mono; the wire format is 48 kHz.
PARAKEET_REPO = "mlx-community/parakeet-tdt-0.6b-v3"
PARAKEET_SAMPLE_RATE = 16_000


def default_socket() -> str:
    """The server's socket, in this user's temporary directory."""
    return os.path.join(tempfile.gettempdir(), "haru.sock")


def upsample_2x(pcm: np.ndarray) -> np.ndarray:
    """24 kHz -> 48 kHz by linear interpolation (enough for speech playback)."""
    x = np.asarray(pcm, dtype=np.float32)
    up = np.empty(2 * len(x), dtype=np.float32)
    up[0::2] = x
    up[1::2] = np.concatenate([(x[:-1] + x[1:]) * 0.5, x[-1:]])
    return up


def downsample_2x(pcm: np.ndarray) -> np.ndarray:
    """48 kHz -> 24 kHz by pairwise means: every two samples map to exactly one."""
    return pcm.reshape(-1, 2).mean(axis=1)


def trim_utterance(pcm_48k: np.ndarray) -> np.ndarray:
    """A turn longer than UTTERANCE_MAX_SECONDS is trimmed to its tail: the
    newest words are the ones a reply needs, and a bounded job keeps the ASR
    worker's CPU time (and, if HARU_ASR_GPU=1, GPU time) bounded too."""
    limit = int(UTTERANCE_MAX_SECONDS * CLIENT_SAMPLE_RATE)
    return pcm_48k[-limit:] if len(pcm_48k) > limit else pcm_48k


def trim_turn_silence(pcm_48k: np.ndarray, window_s: float = 0.02,
                 margin_s: float = 0.25) -> np.ndarray:
    """Cut leading/trailing dead air from a confirmed turn, adapting the
    floor to THIS utterance (15 % of its 95th-percentile window RMS,
    floor 0.003). A walkie-talkie commit arrives with the pre-roll, the
    user's tail and the 3 s wait — 8 s in which 2.5 s was speech. Fed
    like that, the reply conditions mostly on silence (measured
    2026-12-01: degenerate repetition for a clean greeting), and ASR on
    a contended GPU needs ~12 s for it (spec: 0.25 s per 10 s). Trimming
    keeps the SAME audio for ASR and model — one door, one level — and
    if nothing rises above the floor, the original is returned unchanged.
    """
    samples = len(pcm_48k)
    window = max(1, int(window_s * CLIENT_SAMPLE_RATE))
    chunks = samples // window
    if chunks < 4:
        return pcm_48k
    frames = pcm_48k[:chunks * window].astype(np.float64).reshape(chunks, window)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    loud = float(np.percentile(rms, 95))
    if loud <= 1e-6:
        return pcm_48k
    active = np.nonzero(rms > max(0.003, loud * 0.15))[0]
    if not active.size:
        return pcm_48k
    margin = int(margin_s * CLIENT_SAMPLE_RATE)
    start = max(0, int(active[0]) * window - margin)
    end = min(samples, (int(active[-1]) + 1) * window + margin)
    return pcm_48k[start:end] if end > start else pcm_48k


def frames_due(received: int, queued: int, frame_samples: int) -> int:
    """How many model frames are fully fed and not yet stepped. ``received``
    counts samples, ``queued`` counts frames. The generator gets one
    complete() event per due frame; forgetting to fire these is the bug that
    let the model hear a turn while the realtime loop slept."""
    return max(0, received // frame_samples - queued)


# A quiet voice a metre from a MacBook mic arrives near 0.01-0.03 RMS;
# the ASR mel front-end and the model codec were trained on ordinary
# microphone levels. Bringing a committed turn to a reference level before
# EITHER of them hears it keeps speech and room noise in their old
# relation (same gain for both) while putting the turn on-scale.
# Only boost, never lower, and cap the gain so hiss is not amplified
# into speech.
TURN_TARGET_RMS = 0.10
TURN_MAX_GAIN = 8.0


def normalize_utterance(pcm_48k: np.ndarray) -> tuple[np.ndarray, float]:
    """Boost a committed turn to TURN_TARGET_RMS (returns audio, gain).

    Silence and near-silence pass through untouched with gain 1.0: those
    turns are discarded by the word-gate anyway, and boosting them would
    only make the ASR hallucinate words from hiss."""
    pcm = np.asarray(pcm_48k, dtype=np.float32)
    if len(pcm) == 0:
        return pcm, 1.0
    rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))
    if not (rms > 1e-4) or rms >= TURN_TARGET_RMS:
        # `not (rms > ...)` also catches NaN, which must never be scaled.
        return pcm, 1.0
    gain = min(TURN_MAX_GAIN, TURN_TARGET_RMS / rms)
    return np.clip(pcm * gain, -1.0, 1.0).astype(np.float32), float(gain)


class Transcriber:
    """ASR through one helper process (``haru_mlx.asr_worker_process``).

    Keeping Parakeet out of this process is the whole design: the in-process
    version held the GIL through its generate loop and starved the Haru
    worker (a measured 13 s stall mid-conversation, 2026-11-30). As a
    subprocess the worker can only ever make transcripts late, never audio
    stutter. If it dies, transcriptions answer empty and the conversation
    goes on; the next call restarts it.
    """

    def __init__(self, repo: str = PARAKEET_REPO, language: str = "") -> None:
        self._lock = threading.Lock()
        self._proc = None
        self._language = language

    def _spawn(self) -> bool:
        python = os.environ.get("HARU_ASR_PYTHON", sys.executable)
        logger.info("asr: spawning worker with %s (backend=%s)",
                    python, os.environ.get("HARU_ASR_BACKEND", "parakeet"))
        env = dict(os.environ)
        if self._language:
            env.setdefault("HARU_ASR_LANG", self._language)
        if python != sys.executable:
            # a foreign interpreter (e.g. one with mlx-audio installed) still
            # needs to find this package
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            env["PYTHONPATH"] = os.pathsep.join(
                filter(None, [root, env.get("PYTHONPATH", "")]))
        try:
            self._proc = subprocess.Popen(
                [python, "-m", "haru_mlx.asr_worker_process"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, env=env,
            )
            ready = self._proc.stdout.readline()
            if ready and json.loads(ready).get("ok"):
                logger.info("asr: worker process ready")
                return True
        except (OSError, ValueError) as error:
            logger.warning("asr: worker failed to start: %s", error)
        self._proc = None
        return False

    def _kill(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
            except OSError:
                pass
            self._proc = None

    def transcribe(self, pcm_48k: np.ndarray) -> str:
        if len(pcm_48k) < int(UTTERANCE_MIN_SECONDS * CLIENT_SAMPLE_RATE):
            return ""  # too short; the client filters it but be defensive
        payload = np.ascontiguousarray(pcm_48k, dtype="<f4").tobytes()
        with self._lock:
            for _ in range(2):  # one restart allowed per call
                if self._proc is None or self._proc.poll() is not None:
                    self._kill()
                    if not self._spawn():
                        return ""
                try:
                    self._proc.stdin.write(struct.pack("<I", len(payload)) + payload)
                    self._proc.stdin.flush()
                except OSError:
                    self._kill()
                    continue
                line = self._read_answer()
                if line is None:  # the deadline passed while it stayed alive
                    # No restart: a worker starved by the GPU is not kinder
                    # one respawn, and a respawn costs the model-load seconds
                    # the conversation needs for its next turn anyway.
                    logger.warning(
                        "asr: worker answered nothing within %.0f s "
                        "(device busy?) — transcript dropped",
                        ASR_ANSWER_TIMEOUT_SECONDS)
                    self._kill()
                    return ""
                if not line:  # the worker died mid-job
                    self._kill()
                    continue
                try:
                    return str(json.loads(line).get("text", "")).strip()
                except ValueError:
                    self._kill()
                    continue
            logger.warning("asr: worker died twice; transcripts stay empty for now")
            return ""

    def _read_answer(self):
        """One worker line with a deadline. The daemon reader survives a
        timeout only until the killed worker closes the pipe; a killed and
        respawned worker cannot answer late into the next call's slot."""
        box = []
        proc = self._proc  # the pipe of THIS worker, not whatever replaces it

        def reader():
            try:
                box.append(proc.stdout.readline())
            except (OSError, ValueError):
                box.append(b"")  # pipe closed under us: counts as dead

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        thread.join(ASR_ANSWER_TIMEOUT_SECONDS)
        return box[0] if box else None

    def warm(self) -> None:
        """Load the worker and run one silent transcription (see main())."""
        self.transcribe(np.zeros(int(UTTERANCE_MIN_SECONDS * CLIENT_SAMPLE_RATE + 1),
                                 dtype=np.float32))


def bundled_assets() -> dict[str, Any]:
    """Card templates, example cards and the default voice files that exist."""
    root = resources.files("haru_mlx") / "assets"
    templates = card_templates()
    codes = [entry["code"] for entry in templates["languages"]]
    presets = {}
    for code in codes:
        cards = json.loads((root / "cards" / f"{code}.json").read_text(encoding="utf-8"))
        presets[code] = [{"id": key, "label": PRESET_LABELS.get(key, key), "card": card} for key, card in cards.items()]
    voices = {code: str(root / "voices" / f"{code}.flac") for code in codes}
    return {
        "languages": templates["languages"],
        "templates": templates["templates"],
        "presets": presets,
        "voices": {code: path for code, path in voices.items() if Path(path).is_file()},
    }


class NativeServer:
    def __init__(self, backend: LocalBackend, language: str = "en", speak_first: bool = False, seed: int | None = None):
        self.backend = backend
        self.language = language
        self.speak_first = speak_first
        self.seed = seed
        self.assets = bundled_assets()
        if language not in self.assets["templates"]:
            raise ValueError(f"language must be one of {sorted(self.assets['templates'])}")
        self.default_card = render_card(self.assets["presets"][language][0]["card"], self.assets["templates"][language])
        voice = self.assets["voices"].get(language)
        self.default_voice = prepare_reference(load_audio(voice)) if voice else None
        self.step_seconds = 0.0
        self._busy = asyncio.Lock()
        self.gate = Grant.from_env()  # None unless GATE_URL is set (standalone dev)
        # ASR runs on a side thread so transcription doesn't block the asyncio
        # loop or the MLX worker; max_workers=1 keeps responses in order and
        # avoids two parakeet runs competing for GPU memory.
        self._asr_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="haru-asr")
        self._transcriber = Transcriber(language=self.language)

    def measure_step(self) -> None:
        """Time a frame at the live cadence (on the MLX thread, after loading).

        Audio arrives in small blocks over a frame's 133 ms and the CPU is kept
        awake before the step, as in a conversation: back to back a step is
        faster than live, and after an idle frame slower.
        """
        cfg = self.backend.model.config
        session = self.backend.session(SessionSettings(self.default_card, self.default_voice, seed=0))
        session.start()
        blocks = 20
        block = np.zeros(cfg.frame_samples // blocks, dtype=np.float32)
        period = cfg.frame_samples / cfg.sample_rate / blocks
        warm = self.backend.worker.warm
        steps = []
        for _ in range(6):
            start = time.perf_counter()
            for i in range(blocks):
                session.feed(block)
                due = start + (i + 1) * period
                if due - start < blocks * period - warm:
                    time.sleep(max(0.0, due - time.perf_counter()))
                else:
                    while time.perf_counter() < due:
                        time.sleep(0)
            steps.append(session.step().seconds)
        self.step_seconds = float(np.median(steps)) + STEP_ALLOWANCE_SECONDS

    # ------------------------------------------------------------ requests

    def _settings(self, request: dict[str, Any]) -> SessionSettings:
        """A client's START / PREPARE request -> the conversation's settings."""
        system_prompt = self.default_card
        if request.get("system_prompt"):
            system_prompt = str(request["system_prompt"])
        elif request.get("card"):
            language = request.get("language", self.language)
            system_prompt = render_card(request["card"], self.assets["templates"][language])
        reference = self.default_voice
        if request.get("reference_path"):
            reference = prepare_reference(load_audio(request["reference_path"]))
            seconds = len(reference) / self.backend.model.config.sample_rate
            if seconds < REFERENCE_MIN_SECONDS:
                raise ValueError(
                    f"the voice is too short ({seconds:.1f} s after trimming silence); "
                    f"it needs at least {REFERENCE_MIN_SECONDS:g} s of speech"
                )
        guidance = float(request.get("guidance_scale", 1.5))
        return SessionSettings(
            system_prompt=system_prompt,
            reference=reference,
            guidance_scale=min(max(guidance, 1.0), 2.0),  # the valid range
            speak_first=bool(request.get("speak_first", self.speak_first)),
            seed=self.seed,
        )

    def _prepare(self, request: dict[str, Any]):
        """``(session, model frame 0)`` with the prompt run; on the MLX thread."""
        session = self.backend.session(self._settings(request))
        return session, session.start()

    async def _wait_for_start(self, read_message, send_json):
        """Serve PREPARE messages until START; returns START's ``(session, frame 0)``."""
        worker = self.backend.worker
        ready = None  # (request key, session, frame 0)
        building = None  # (request key, task)
        seq = 0

        async def build(key: str, request: dict[str, Any], seq: int) -> None:
            nonlocal ready
            try:
                session, first = await worker.run(self._prepare, request)
            except Exception as error:
                await send_json(READY, {"seq": seq, "ok": False, "message": str(error)})
                return
            ready = (key, session, first)
            logger.info("prepared: %d prompt positions in %.2f s", session.prompt_length, first.seconds)
            await send_json(READY, {"seq": seq, "ok": True})

        try:
            while True:
                kind, payload = await read_message()
                request = json.loads(payload) if payload else {}
                key = json.dumps(request, sort_keys=True)
                if kind == START:
                    break
                if kind != PREPARE:
                    continue
                seq += 1
                if building:
                    building[1].cancel()  # skipped by the MLX thread unless it already runs
                    building = None
                if ready and ready[0] == key:
                    await send_json(READY, {"seq": seq, "ok": True})
                    continue
                ready = None
                building = (key, asyncio.ensure_future(build(key, request, seq)))
            if building and building[0] == key:
                await building[1]
            if ready and ready[0] == key:
                return ready[1:]
            return await worker.run(self._prepare, request)
        finally:
            if building:
                building[1].cancel()

    # ------------------------------------------------------------- clients

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        worker = self.backend.worker
        cfg = self.backend.model.config
        frame_samples, sample_rate = cfg.frame_samples, cfg.sample_rate
        write_lock = asyncio.Lock()

        async def send(kind: int, payload: bytes) -> None:
            async with write_lock:
                writer.write(struct.pack("<BI", kind, len(payload)) + payload)
                await writer.drain()

        async def send_json(kind: int, value: dict[str, Any]) -> None:
            await send(kind, json.dumps(value, ensure_ascii=False).encode("utf-8"))

        async def read_message() -> tuple[int, bytes]:
            kind, length = struct.unpack("<BI", await reader.readexactly(5))
            return kind, await reader.readexactly(length)

        async def send_frame(frame: Frame) -> None:
            pcm = upsample_2x(frame.audio).astype("<f4").tobytes()
            await send(FRAME, struct.pack("<If", frame.index, 1000 * frame.seconds) + pcm)
            if frame.text:
                await send(TEXT, frame.text.encode("utf-8"))

        step_ms = 1000 * self.step_seconds
        quantize = self.backend.quantize
        await send_json(
            ASSETS,
            {
                **self.assets,
                "default_language": self.language,
                "step_ms": step_ms,
                "precision": f"int{quantize}" if quantize else "bf16",
                "model": self.backend.model_path,
            },
        )
        # The gate speaks before we spend a single forward pass on the prompt.
        gate_task = None
        revoked = asyncio.Event()
        if self.gate is not None:
            loop = asyncio.get_running_loop()
            ok, reason = await loop.run_in_executor(None, self.gate.start)
            if not ok:
                await send_json(GRANT, {"state": "refused", "reason": reason})
                await send_json(ERROR, {"message": "power gate: " + reason,
                                        "reason": "power"})
                return
            await send_json(GRANT, {"state": "granted",
                                    "seconds_left": int(self.gate.seconds_left),
                                    "model": self.gate.model})

            async def keepalive() -> None:
                """Renew well inside the grant; any 'no' ends the conversation."""
                renew_s = float(os.environ.get("HARU_GATE_RENEW_S", "60"))
                while not revoked.is_set():
                    await asyncio.sleep(renew_s)
                    ok, reason = await loop.run_in_executor(None, self.gate.renew)
                    if ok:
                        try:
                            await send_json(GRANT, {"state": "granted",
                                                    "seconds_left": int(self.gate.seconds_left),
                                                    "model": self.gate.model})
                        except (ConnectionError, asyncio.IncompleteReadError):
                            revoked.set()  # client left; the grant ends elsewhere
                            return
                    if not ok:
                        logger.info("gate: revoked (%s)", reason)
                        revoked.set()
                        try:
                            await send_json(GRANT, {"state": "revoked",
                                                    "reason": str(reason)})
                            await send(TEXT, GATE_FAREWELL.encode("utf-8"))
                            await send_json(ERROR, {"message": str(reason),
                                                    "reason": "power"})
                        except (ConnectionError, asyncio.IncompleteReadError):
                            pass
                        writer.close()
                        return
                return

            gate_task = asyncio.ensure_future(keepalive())

        try:
            session, first = await self._wait_for_start(read_message, send_json)
        except (asyncio.IncompleteReadError, ConnectionError):
            if gate_task is not None:
                gate_task.cancel()
                self.gate.end()
            raise
        except Exception as error:
            if gate_task is not None:
                gate_task.cancel()
                self.gate.end()
            await send_json(ERROR, {"message": str(error)})
            return

        ratio = CLIENT_SAMPLE_RATE // sample_rate
        await send_json(
            HELLO,
            {"sample_rate": CLIENT_SAMPLE_RATE, "frame_samples": frame_samples * ratio, "step_ms": step_ms},
        )
        await send_frame(first)
        logger.info("conversation started (%d prompt positions)", session.prompt_length)

        complete: asyncio.Queue[float] = asyncio.Queue()  # arrival time of each whole user frame
        steps: list[float] = []

        async def transcribe_utterance(pcm_48k: np.ndarray) -> None:
            # One turn, one level: the same normalized audio is transcribed
            # and fed to the model, so ASR and model agree on what was said.
            pcm_48k, gain = normalize_utterance(pcm_48k)
            if gain != 1.0:
                logger.info("asr: utterance gain %.1fx (quiet voice brought to level)", gain)
            trimmed = trim_turn_silence(pcm_48k)
            if len(trimmed) != len(pcm_48k):
                logger.info("asr: silence trimmed %.1f s -> %.1f s",
                            len(pcm_48k) / CLIENT_SAMPLE_RATE,
                            len(trimmed) / CLIENT_SAMPLE_RATE)
                pcm_48k = trimmed
            try:
                loop = asyncio.get_running_loop()
                text = await loop.run_in_executor(
                    self._asr_executor, self._transcriber.transcribe, pcm_48k)
            except Exception as error:
                logger.exception("asr failed: %s", error)
                return
            if not text:
                logger.info("asr: (empty) %d samples", len(pcm_48k))
                debug = os.environ.get("HARU_ASR_DEBUG", "")
                if debug:  # one file per run's last utterance: see what reached ASR
                    import wave
                    with wave.open(debug, "wb") as handle:
                        handle.setnchannels(1); handle.setsampwidth(2)
                        handle.setframerate(CLIENT_SAMPLE_RATE)
                        handle.writeframes((np.clip(pcm_48k, -1, 1)
                                           * 32767).astype("<i2").tobytes())
                    logger.info("asr: debug wav written to %s", debug)
                return
            logger.info("asr: %s", text)
            try:
                await send(TRANSCRIPT, text.encode("utf-8"))
            except (ConnectionError, asyncio.IncompleteReadError):
                pass  # the client left while we were transcribing
            # Words are the door to the model's ears. A turn of pure noise
            # (mic clicks, breath, the room) transcribes to nothing and is
            # discarded — feeding it would have the model hallucinate a
            # conversation around sounds nobody spoke (live complaint,
            # 2026-12-01: a "Yeah." turned into a 30 s podcast intro).
            # The turn goes in with 2 s of lead silence: the model must be
            # listening when the speech arrives (measured 2026-12-01 —
            # without it: silence; 0-1 s: podcast openings; 2 s: in
            # character, twice).
            feed_user_audio(pcm_48k, lead_silence=TURN_LEAD_SECONDS)


        async def generate() -> None:
            while True:
                arrived = await complete.get()
                if revoked.is_set():
                    return
                logger.debug("generate: woke for frame %d", feed_state["queued"])
                frame = await worker.run(session.step)
                worker.expect(arrived + frame_samples / sample_rate)
                steps.append(frame.seconds)
                await send_frame(frame)
                if frame.done:
                    return

        task = asyncio.ensure_future(generate())
        feed_state = {"received": 0, "queued": 0, "warned": False,
                      "leftover": np.zeros(0, dtype=np.float32)}

        def feed_user_audio(pcm_48k: np.ndarray, lead_silence: float = 0.0) -> None:
            """One user turn into the model's ears — the single door: the
            AUDIO path streams through it, the UTTERANCE path confirms words
            first and then feeds whole turns. Advancing the counters fires
            the generate loop's complete events; its reply follows the turn.
            A burst-fed turn carries its own lead silence: a live mic would
            deliver it, a walkie-talkie commit must bring it."""
            lead = np.zeros(int(lead_silence * CLIENT_SAMPLE_RATE), dtype=np.float32)
            x = np.concatenate([feed_state["leftover"], lead, pcm_48k.astype(np.float32, copy=False)])
            even = len(x) // 2 * 2
            feed_state["leftover"] = x[even:]
            pcm24 = downsample_2x(x[:even])
            if not len(pcm24):
                return
            worker.submit(session.feed, pcm24)
            feed_state["received"] += len(pcm24)
            due = frames_due(feed_state["received"], feed_state["queued"], frame_samples)
            logger.info("asr: fed %.1fs into the model (%d frames total)",
                        len(pcm24) / sample_rate, feed_state["received"] // frame_samples)
            for _ in range(due):
                feed_state["queued"] += 1
                complete.put_nowait(time.perf_counter())
        try:
            while True:
                kind, payload = await read_message()
                if kind == UTTERANCE:
                    # Float32 mono PCM at 48 kHz (the same wire format as AUDIO).
                    # Transcribe on the ASR thread; reply with TRANSCRIPT. A run
                    # away turn is trimmed to its tail: the newest words are the
                    # ones a reply needs, and a bounded job keeps the ASR
                    # worker's CPU time (and, if HARU_ASR_GPU=1, GPU time)
                    # bounded too.
                    pcm = trim_utterance(np.frombuffer(payload, dtype="<f4").astype(np.float32, copy=False))
                    logger.info("asr: utterance %.1f s received", len(pcm) / CLIENT_SAMPLE_RATE)
                    asyncio.ensure_future(transcribe_utterance(pcm))
                    continue
                if kind != AUDIO:
                    continue
                feed_user_audio(np.frombuffer(payload, dtype="<f4"))
                backlog_frames = (feed_state["received"] - feed_state["queued"]) / frame_samples
                if backlog_frames > 8 and not feed_state["warned"]:
                    feed_state["warned"] = True
                    logger.warning("input backlog: %.0f frames queued ahead of "
                                   "the model — the realtime loop is being "
                                   "starved", backlog_frames)
                elif backlog_frames < 2 and feed_state["warned"]:
                    feed_state["warned"] = False
                    logger.info("input backlog drained")
        finally:
            if gate_task is not None:
                gate_task.cancel()
                self.gate.end()
            task.cancel()
            worker.expect(None)
            # This conversation stops submitting transcriptions with its read
            # loop; the executor is server-wide and must survive the client
            # (a per-conversation shutdown() would strand every later
            # session: "cannot schedule new futures after shutdown"). An
            # in-flight transcript closes over this connection's writer, so
            # it hits the ConnectionError guard above, never the next client.
            if steps:
                ms = 1000 * np.array(steps)
                logger.info(
                    "client left: %d frames, step ms p50 %.1f p95 %.1f max %.1f (estimate %.1f)",
                    len(steps), np.percentile(ms, 50), np.percentile(ms, 95), ms.max(), step_ms,
                )

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._busy.locked():
            writer.close()
            return
        async with self._busy:
            logger.info("client connected")
            try:
                await self._serve(reader, writer)
            except (asyncio.IncompleteReadError, ConnectionError):
                pass
            finally:
                writer.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="haru-mlx-native", description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", help="checkpoint directory")
    source.add_argument("--hf-repo", help=f"Hugging Face repository (default: {DEFAULT_REPO})")
    parser.add_argument(
        "--quantize", choices=("8", "none"), default="none",
        help="'none' keeps the checkpoint's bfloat16; '8' stores the backbone with 8 bits per weight "
        "(a frame is faster and the model smaller)",
    )
    parser.add_argument("--socket", default=default_socket(), help="default: haru.sock in the temporary directory")
    parser.add_argument("--language", default="en", help="language of the default card and voice")
    parser.add_argument("--speak-first", action="store_true", help="the model opens the conversation")
    parser.add_argument("--seed", type=int, help="fixed sampling seed for every conversation")
    parser.add_argument("--warm-ms", type=float, default=30.0, help="keep the CPU awake this long before each frame is due (0: off)")
    parser.add_argument("--verbose", action="store_true", help="log DEBUG too (frame wakes, worker submits)")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    # Debugging hook: `kill -USR1 <pid>` dumps every thread's Python stack
    # into the server log (faulthandler); `kill -USR2` dumps to a file and
    # keeps running. Turns "it hangs" into "here is where it hangs".
    faulthandler.register(signal.SIGUSR1, chain=False)  # dump + keep running
    faulthandler.register(signal.SIGUSR2, open("/tmp/haru-stacks.txt", "w"), chain=False)
    backend = LocalBackend(
        args.model or args.hf_repo or DEFAULT_REPO,
        quantize=None if args.quantize == "none" else int(args.quantize),
        warm_seconds=args.warm_ms / 1000,
    )
    server = NativeServer(backend, args.language, args.speak_first, args.seed)
    logger.info("loading %s", backend.model_path)
    backend.load_blocking()
    backend.worker.submit(server.measure_step).result()
    # Loading Parakeet inside the first transcription would stall the audio
    # loop for a second; do it now, while the client is still connecting.
    try:
        server._asr_executor.submit(server._transcriber.warm).result(timeout=120)
    except Exception as error:  # a missing ASR model must not stop the conversation
        logger.warning("asr unavailable (transcripts off): %s", error)

    async def run() -> None:
        # talk.sh stops this server with a signal; asyncio finally-blocks do
        # not run on a default SIGTERM, and an orphaned grant would hold the
        # house's one voice slot for the rest of its deadline. End the grant
        # on the way out.
        loop = asyncio.get_running_loop()
        import signal as _signal
        stop = loop.create_future()
        def _stop_once() -> None:
            if not stop.done():
                stop.set_result(None)
        for sig in (_signal.SIGTERM, _signal.SIGINT):
            loop.add_signal_handler(sig, _stop_once)
        if os.path.exists(args.socket):
            os.unlink(args.socket)
        listener = await asyncio.start_unix_server(server.handle, path=args.socket)
        # Clients that start this process wait for this line.
        print(f"[native] ready on {args.socket} (step {1000 * server.step_seconds:.0f} ms)", flush=True)
        async with listener:
            serve = asyncio.ensure_future(listener.serve_forever())
            await stop
            # The one voice slot belongs back to the house, even when the
            # stop is a signal and no conversation finally-block runs.
            try:
                await loop.run_in_executor(None, server.gate.end)
            except Exception:
                pass
            serve.cancel()

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
    finally:
        # The process-level home of the ASR executor's shutdown: the warm()
        # worker thread and any last transcription are done or dropped here,
        # not when one client leaves (see _serve's finally).
        server._asr_executor.shutdown(wait=False)


if __name__ == "__main__":
    main()
