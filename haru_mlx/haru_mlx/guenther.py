"""The split voice chain: the model-free server behind the same client.

``python -m haru_mlx.guenther`` listens on the socket the Swift client already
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
    FLUXIBRI_CORE        fluxibri_core checkout    (~/Projects/fluxibri_core)
    FLUXIBRI_MEMORY      shared memory dir         (<core>/tasks/memory)
    NOTES_DIR            note sandbox for edits    (~/.fluxibri/notes)
"""

from __future__ import annotations

import array
import io
import json
import logging
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import wave

from .gate import Grant

logger = logging.getLogger("haru_mlx.guenther")

FRAME_SAMPLES = 4800            # 100 ms at 48 kHz, what the client's clock wants
STEP_MS = 100.0
SEND_PACE = 0.025               # frames leave at 4x realtime: buffer-friendly
FINAL_MAX_TOKENS = 220          # one or two spoken sentences, no essay
TOOL_CALL_MAX_TOKENS = 96       # a tool call is JSON, not a preamble
IN_RATE = 48000                 # the client speaks 48 kHz float32
ASR_RATE = 16000                # what Vosk wants to hear

AUDIO, START, PREPARE, UTTERANCE = 0x01, 0x02, 0x03, 0x04
HELLO, FRAME, TEXT, ASSETS, ERROR, READY, TRANSCRIPT, GRANT_MSG = 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17

PERSONA = os.environ.get("CHAIN_PERSONA") or (
    "Du bist Günther, der Assistent des Hauses. Antworte auf Deutsch, mündlich "
    "und in ein bis zwei kurzen Sätzen. Wenn jemand dich bittet, etwas zu "
    "merken, nachzuschlagen, zu suchen oder zu notieren, rufe WIRKLICH das "
    "passende Werkzeug auf, bevor du antwortest — ein versprochenes Merken "
    "ohne Werkzeugaufruf ist ein verlorenes Gedächtnis. Gefragt nach deinen "
    "Fähigkeiten: du hörst zu, merkst dir Dinge, schreibst und liest Notizen, "
    "suchst im Web und fragst das Tor nach der Energie — und du rufst die "
    "Werkzeuge wirklich auf, die du erwähnst. Sprich nur über Wissen und "
    "Werkzeugergebnisse, die wirklich vorliegen: ohne Werkzeugaufruf hat keine "
    "Recherche stattgefunden, auch wenn du die Antwort weißt. Kündige keine "
    "Werkzeugaufrufe an; rufe sie auf."
)


PERSONA_TOOLS = (
    "Werkzeuge: web_search (aktuelle Fakten), web_fetch (eine Seite lesen), "
    "power_status (Sonne, Überschuss, Freigaben des Hauses — bei solchen Fragen "
    "IMMER das Werkzeug benutzen, nie raten), memory_save/memory_search (das "
    "Gedächtnis des Hauses), note_list/note_read/note_write (Notizen). "
    "Ein, zwei Werkzeuge pro Frage genügen; danach mündlich und kurz antworten."
)

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Das Web absuchen (Bing). Für aktuelle Nachrichten, Zahlen, Fakten: konkrete Stichwörter mit Jahreszahl statt Füllwörtern wie 'aktuell' oder 'offen' — die ziehen Bayern-Listen für Hamburg-Fragen.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "max_results": {"type": "integer", "minimum": 1, "maximum": 8}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "web_fetch",
        "description": "Eine Webseite als Text holen.",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string"}}, "required": ["url"]}}},
    {"type": "function", "function": {
        "name": "power_status",
        "description": "Echte Energiedaten des Hauses vom Tor: PV, surplus, Tier, Freigaben, Modus.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "memory_save",
        "description": "Dem Haus etwas merken (Dauer-Fakt) oder ein Ereignis ins Tagebuch.",
        "parameters": {"type": "object", "properties": {
            "text": {"type": "string"},
            "kind": {"type": "string", "enum": ["fact", "episode"]}},
            "required": ["text"]}}},
    {"type": "function", "function": {
        "name": "memory_search",
        "description": "Im Gedächtnis des Hauses nachschlagen.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "note_list",
        "description": "Notizen auflisten.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "note_read",
        "description": "Eine Notiz lesen.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string"}}, "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "note_write",
        "description": "Eine Notiz anlegen oder überschreiben (Text, kein Anhängen).",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string"},
            "text": {"type": "string"}}, "required": ["name", "text"]}}},
]

USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) fluxibri-voice/1.0"


def get_json(url: str, timeout: float = 15.0) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read() or b"{}")


def search_query(query: str) -> str:
    """ASR and kitchen German are not search syntax.

    "Balkonsola" is what a microphone (or a hurried human) says; the index
    knows "Balkonkraftwerk". Keep the model's words otherwise — this is a
    spelling correction, not a second search engine.
    """
    text = " ".join(str(query or "").split())
    text = re.sub(r"\bbalkonsola(?:r)?\b", "Balkonkraftwerk", text,
                  flags=re.IGNORECASE)
    text = re.sub(r"\beinspeisu\b", "Einspeisung", text, flags=re.IGNORECASE)
    return text


def search_query_from_request(heard: str) -> str:
    """A usable web query even when a small model fumbles the tool call.

    The routing decision is ours; the query text need not be. Keep the
    user's topic, drop the polite wrapper and the search verb. If nothing
    remains ("kannst du etwas im Internet?"), return empty and let the
    model choose instead of searching for the word "etwas".
    """
    text = str(heard or "").strip()
    modal = ChainServer.WEB_REQUEST_MODAL.search(text.lower())
    if modal:
        text = text[modal.end():]
    match = re.search(r"\bnach\s+(.+?)\s+(?:suchen|recherchieren|googlen)\b",
                      text, flags=re.IGNORECASE)
    if not match:
        match = re.search(r"\b(?:über|ueber)\s+(.+?)\s+"
                          r"(?:suchen|recherchieren|googlen|herausfinden|"
                          r"rausfinden|sagen)\b", text, flags=re.IGNORECASE)
    if match:
        text = match.group(1)
    else:
        text = ChainServer.WEB_SEARCH_VERB.sub(" ", text)
        text = re.sub(r"\b(internet|web|netz)\b", " ", text,
                      flags=re.IGNORECASE)
    text = re.sub(r"\b(bitte|mal|mir|doch|einem|einen|einer|"
                  r"informationen|information|infos?|"
                  r"etwas|was|es|gibt|für|im|in|zum|zur|zu|dem|den|"
                  r"der|die|das)\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(was|wie)\s+es\s+(?:gibt|ist)\b", " ", text,
                  flags=re.IGNORECASE)
    text = re.sub(r"^(?:wie|was)\s+(?:viele|viel|ist|sind)\s+", " ",
                  text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(?:ist|sind|gibt)\s*$", "", text,
                  flags=re.IGNORECASE)
    text = re.sub(r"\b(internet|web|netz)\b", " ", text,
                  flags=re.IGNORECASE)
    text = re.sub(r"[?,!.]", " ", text)
    return " ".join(text.split())


def web_search(query: str, max_results: int = 5) -> str:
    """Bing's RSS output (`format=rss`) — real XML, no HTML scraping, no API
    key. DuckDuckGo turned to a 202-challenge page for non-JS clients
    (measured 2026-12-01); rule 7 forbids API *providers* for compute, but
    reading a public search feed with a GET is neither cloud nor fallback.
    The results are the web's words, not the model's, which is the point."""
    import xml.etree.ElementTree as ET
    query = search_query(query)
    if not query:
        return "kein suchbegriff"
    url = ("https://www.bing.com/search?q=" + urllib.parse.quote_plus(query)
           + "&format=rss&mkt=de-DE&setlang=de&cc=DE&count=10")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=15.0) as response:
        raw = response.read()
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return "suche: unlesbare antwort"
    lines = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        desc = (item.findtext("description") or "").strip()
        if title:
            lines.append("%d. %s — %s — %s" % (len(lines) + 1, title, desc[:200], link))
        if len(lines) >= max_results:
            break
    return "\n".join(lines) if lines else "keine treffer"


def web_fetch(url: str, max_chars: int = 1500) -> str:
    if not url.startswith(("http://", "https://")):
        return "Fehler: nur http(s)"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=15.0) as response:
        raw = response.read(400_000).decode("utf-8", "replace")
    from html.parser import HTMLParser

    class Text(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.parts, self._skip = [], 0

        def handle_starttag(self, tag, attrs):
            if tag in ("script", "style", "nav", "footer"):
                self._skip += 1

        def handle_endtag(self, tag):
            if tag in ("script", "style", "nav", "footer") and self._skip:
                self._skip -= 1

        def handle_data(self, data):
            if not self._skip and data.strip():
                self.parts.append(data.strip())

    parser = Text()
    parser.feed(raw)
    return " ".join(parser.parts)[:max_chars]


def safe_note_name(name: str) -> str:
    """The edit sandbox is a name game: no paths, no parents, always .md."""
    name = str(name).strip().lower().replace(" ", "-")
    name = "".join(ch for ch in name if ch.isalnum() or ch in "-_.äöüß")
    name = name.strip("._") or "notiz"
    return (name[:40] + ".md").replace("..", "-")


class WorkerError(Exception):
    pass


class ClientGone(Exception):
    """The listener left mid-sentence; the session ends, the turn dies,
    the process and the grant cleanup continue as if asked politely."""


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
    """Parakeet on this machine's GPU, in the worker process the upstream server uses.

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
                [sys.executable, "-m", "haru_mlx.asr_worker_process"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                # Ctrl+C in talk.sh's foreground must not traceback through
                # the worker's pipes; the parent's exit closes them anyway
                # (field log 2026-12-02: KeyboardInterrupt dump in the session log)
                start_new_session=True)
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


def _memory_store():
    """The SAME store ask.py and agent_loop write to — one journal, no fork."""
    import importlib.util
    core = os.environ.get("FLUXIBRI_CORE",
                          os.path.expanduser("~/Projects/fluxibri_core"))
    spec = importlib.util.spec_from_file_location("fluxibri_memory",
                                                  os.path.join(core, "scripts", "memory.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = os.environ.get("FLUXIBRI_MEMORY") or os.path.join(core, "tasks", "memory")
    return module.Memory(root)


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
        self.gate_url = os.environ.get("GATE_URL", "").rstrip("/")
        self.notes_dir = os.environ.get(
            "NOTES_DIR", os.path.expanduser("~/.fluxibri/notes"))
        self.grant_seconds = 0
        self._memory = None
        self.history = []          # (user, assistant) pairs of THIS session
        self.active_grant = None   # what a SIGTERM still owes the gate
        self._last_answered = None  # (transcript, monotonic) for the echo window

    # -- framing ----------------------------------------------------------
    def send(self, conn: socket.socket, kind: int, payload: bytes) -> None:
        header = struct.pack("<BI", kind, len(payload))
        with self.lock:
            try:
                conn.sendall(header + payload)
            except OSError:
                raise           # writer's caller decides; never spin into the void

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
        message = self.read_message(conn)
        if message is None:
            return                      # the readiness probe from talk.sh — a health ping, not a client
        kind, payload = message
        if kind != START:
            logger.warning("expected start, got 0x%02x", kind)
            return
        logger.info("start: %s", payload[:120])

        grant = Grant.from_env()
        self.active_grant = grant
        if grant is not None:
            ok, reason = grant.start()
            if not ok:
                self.send_json(conn, GRANT_MSG, {"state": "refused", "reason": reason})
                self.send_json(conn, ERROR, {"reason": "power",
                                             "message": "Die Sonne reicht gerade nicht."})
                return
            self.send_json(conn, GRANT_MSG, {"state": "granted",
                                             "seconds_left": grant.seconds_left})
        self.history = []           # a session remembers its own conversation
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
        self.active_grant = None
        logger.info("session ended")

    def handle_utterance(self, conn, raw: bytes, grant) -> bool:
        # (returns False the moment the socket dies, so the session loop ends)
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
            self.grant_seconds = grant.seconds_left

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
        if self._should_drop_duplicate(heard, time.monotonic()):
            logger.info("turn dropped: echo of an answered sentence (%.1fs)",
                        time.monotonic() - t0)
            return True
        self.send(conn, TRANSCRIPT, heard.encode("utf-8"))
        t_asr = time.monotonic() - t0

        t1 = time.monotonic()
        try:
            answer, first_audio = self.think_speak(conn, heard, t1)
        except ClientGone:
            return False
        except (OSError, ValueError, WorkerError) as error:
            logger.warning("turn failed: %r", error)
            self.send_json(conn, ERROR, {"reason": "brain", "message": "Der Kopf ist gerade nicht zu erreichen."})
            return True
        if answer:
            self._last_answered = (heard, time.monotonic())
            self.history.append(("user", heard))
            self.history.append(("assistant", answer))
        elapsed = time.monotonic()
        logger.info("turn: asr %.2fs brain %.2fs first-audio %.2fs total %.2fs | "
                    "du: %s | günther: %s",
                    t_asr, elapsed - t1,
                    first_audio if first_audio is not None else -1,
                    elapsed - t0,
                    heard[:120].replace("\n", " "),
                    answer[:70].replace("\n", " "))
        return True

    # -- tools --------------------------------------------------------------
    def run_tool(self, name: str, args: dict) -> str:
        try:
            if name == "web_search":
                query = args.get("query", "")
                result = web_search(query, int(args.get("max_results", 5)))
                logger.info("web_search query=%r -> %d chars", query, len(result))
                return result
            if name == "web_fetch":
                return web_fetch(args.get("url", ""))
            if name == "power_status":
                if not self.gate_url:
                    return "kein Gate konfiguriert (GATE_URL leer)"
                power = get_json(self.gate_url + "/power", 8.0)
                # structure lesson of 2026-12-01: the gate nests its signals
                # (signals/decision/voice) and a top-level guess silently read
                # as "no data" — the model then invented 119 W. Units spelled.
                sig = power.get("signals") or {}
                dec = power.get("decision") or {}
                voice = power.get("voice") or {}
                parts = [
                    "PV: %s W | Last: %s W | UEBERSCHUSS: %s W (Watt, nicht kWh)"
                    % (sig.get("pv_w"), sig.get("load_w"), dec.get("surplus_w")),
                    "interaktiv erlaubt: %s | tier: %s | modell: %s | grund: %s"
                    % (dec.get("allowed"), dec.get("tier"), dec.get("model"),
                       dec.get("reason")),
                ]
                if voice:
                    parts.append("voice: erlaubt=%s minuten=%s busy=%s"
                                 % (voice.get("allowed"),
                                    (self.grant_seconds or voice.get("seconds", 0)) // 60,
                                    voice.get("busy")))
                energy = power.get("energy") or {}
                if energy:
                    parts.append("background-budget: %s/%s Wh benutzt"
                                 % (energy.get("used_wh"), energy.get("budget_wh")))
                if power.get("next_window_s") is not None:
                    parts.append("naechstes fenster in s: %s" % power["next_window_s"])
                return "\n".join(parts)[:1200] or "keine signale"
            if name == "memory_save":
                if self._memory is None:
                    self._memory = _memory_store()
                text = args.get("text", "").strip()
                if not text:
                    return "leerer Text"
                if args.get("kind", "fact") == "episode":
                    self._memory.append({"task": "voice", "prompt": "(gesprochen)",
                                         "answer": text, "model": self.model})
                else:
                    self._memory.add_fact(text, source="voice")
                return "gemerkt"
            if name == "memory_search":
                if self._memory is None:
                    self._memory = _memory_store()
                hits = self._memory.recall(args.get("query", ""), k=4, max_tokens=400)
                return "\n".join(h["text"] if isinstance(h, dict) else str(h)
                                  for h in hits) or "nichts gefunden"
            if name in ("note_list", "note_read", "note_write"):
                os.makedirs(self.notes_dir, exist_ok=True)
                if name == "note_list":
                    files = sorted(f for f in os.listdir(self.notes_dir) if f.endswith(".md"))
                    return "\n".join(files) or "keine notizen"
                path = os.path.join(self.notes_dir, safe_note_name(args.get("name", "")))
                if name == "note_read":
                    try:
                        with open(path, "r", encoding="utf-8") as handle:
                            return handle.read(4000)
                    except FileNotFoundError:
                        return "notiz existiert nicht"
                text = str(args.get("text", ""))[:20000]
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(text)
                return "geschrieben: " + os.path.basename(path)
            return "unbekanntes werkzeug: " + name
        except Exception as error:                 # a tool fails into text, never into the loop
            return "werkzeug-fehler: %r" % (error,)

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

    # A 9b that "decides" to use memory often just claims it did (measured
    # 2026-12-01: "Ich habe mir gemerkt…" — nothing on disk). The chain does
    # the deciding: intent verbs name the exact tool, and llama.cpp honours
    # a named tool_choice as a hard demand. Models lie; routing does not.
    # (verb fragments, matched lowercased and umlaut-insensitive)
    INTENT_TOOLS = (
        (("notiz", "schreib in", "schreib mir", "notier"), "note_write"),
        (("merk dir", "merke dir", "vergiss nicht", "gedaechtnis", "gedächtnis"), "memory_save"),
        # power before web: "wie viel Überschuss" is a meter question,
        # even though "wie viel" also occurs in web questions.
        (("überschuss", "uberschuss", "sonne", "watt", "kwh", "akku", "energie",
          "freigabe", "wie lange", "pv", "netz"), "power_status"),
        (("such", "recherch", "googl", "aktuell", "nachricht", "wer ist", "was ist los",
          "wie viele", "wieviel", "wie viel"), "web_search"),
    )

    CAPABILITY_QUESTION = re.compile(
        r"\b(kannst du|koennen sie|können sie|was kannst|welche aufgaben|"
        r"welche werkzeuge|bist du in der lage)\b")
    WEB_REQUEST_MODAL = re.compile(
        r"\b(kannst du|kannste|koenntest du|könntest du|wuerdest du|würdest du|"
        r"koennen sie|können sie)\b")
    WEB_PLACE = re.compile(r"\b(internet|web|netz)\b")
    WEB_SEARCH_VERB = re.compile(
        r"\b(recherchier\w*|googl\w*|herausfind\w*|rausfind\w*|such\w*)\b")
    WEB_REQUEST_FILLER = frozenset(
        "aber bitte das dem den der die ein eine einen im in internet web netz "
        "mal mir doch von vom zu zum zur über ueber und oder".split())
    # "etwas/was", a named topic after "nach", or explicit information.
    # "kannst du im Internet recherchieren?" has none: it asks about a
    # capability. "kannst du etwas im Internet?" is an elliptical ORDER,
    # even though the verb fell off the end (field case, 2026-12-02).
    WEB_REQUEST_OBJECT = re.compile(
        r"\b(etwas|was|infos?|informationen|das|dies|jenes|"
        r"nach\s+\S+|herausfinden|rausfinden)\b")

    # Two tiers, learned the field way (2026-12-02): Germans phrase orders
    # as questions — "Kannst du dir merken, dass…" is an ORDER, while
    # "Kannst du im Internet recherchieren?" is small talk about abilities.
    # Tier 1 wins over the modal guard; a concrete web request is tier 1 too.
    STRONG_INTENTS = (
        (("merk dir", "dir merken", "merke dir", "vergiss nicht", "behalt",
          "ins gedächtnis", "ins gedaechtnis"), "memory_save"),
        (("notiz", "notier", "schreib mir", "schreib in"), "note_write"),
    )

    @classmethod
    def _is_capability_question(cls, lowered: str) -> bool:
        return bool(cls.CAPABILITY_QUESTION.search(lowered))

    @classmethod
    def _is_web_request(cls, lowered: str) -> bool:
        """A polite question is an order once it names the work or topic.

        "Kannst du im Internet recherchieren?" asks about an ability and stays
        free. "Kannst du etwas im Internet?" and "Kannst du recherchieren,
        was es ... gibt?" are real searches: the second one never even needs
        the word "Internet" (field log 2026-12-02), and without this branch
        it fell through to the capability guard and was answered as talk.
        """
        modal = cls.WEB_REQUEST_MODAL.search(lowered)
        if not modal or re.match(r"^\s*was\s+kannst\b", lowered):
            return False
        place = cls.WEB_PLACE.search(lowered)
        obj = cls.WEB_REQUEST_OBJECT.search(lowered)
        if place and obj:
            return True
        verb = cls.WEB_SEARCH_VERB.search(lowered)
        if not verb:
            return False
        # A bare "kannst du suchen?" is still a capability question. Any
        # content word outside the modal, verb and grammatical filler is a
        # topic the user wants researched.
        outside = lowered[modal.end():verb.start()] + " " + lowered[verb.end():]
        words = re.findall(r"[a-zäöüß]+", outside)
        return any(len(word) >= 3 and word not in cls.WEB_REQUEST_FILLER
                   for word in words)

    def _tool_for_turn(self, lowered: str) -> str:
        forced = next((tool for verbs, tool in self.STRONG_INTENTS
                       if any(v in lowered for v in verbs)), "")
        if forced:
            return forced
        if self._is_web_request(lowered):
            return "web_search"
        if self._is_capability_question(lowered):
            # "Kannst du im Internet recherchieren?" asks about abilities.
            # No forced search, and the answer must not claim one is running.
            return ""
        return self._forced_tool(lowered)

    def _should_drop_duplicate(self, heard, now):
        """Reverb and queue backlogs hand the same sentence in several pieces
        (live: one question, four turns, 45 s each). A same-text repeat
        inside 10 s of having ANSWERED that text is an echo, not a re-ask.
        """
        last = getattr(self, "_last_answered", None)
        return bool(last) and heard == last[0] and (now - last[1]) < 10.0

    def _forced_tool(self, lowered: str) -> str:
        for verbs, tool in self.INTENT_TOOLS:
            if any(verb in lowered for verb in verbs):
                return tool
        return ""

    def think_speak(self, conn, heard: str, t_start: float):
        """Think out loud: tool rounds are request/response, the FINAL round
        streams SSE through the gate and every finished sentence goes
        straight to the mouth while the engine still has words coming.
        Measured effect (2026-12-01): first audio at ~2.2 s into the turn
        instead of ~5 s behind the whole answer. Returns (text, first_audio).
        """
        messages = [{"role": "system", "content": PERSONA + "\n\n" + PERSONA_TOOLS}]
        for speaker, words in self.history[-8:]:
            messages.append({"role": speaker, "content": words})
        messages.append({"role": "user", "content": heard})
        lowered = heard.lower()
        forced = self._tool_for_turn(lowered)
        capability_only = self._is_capability_question(lowered) and not forced
        if capability_only and self.WEB_PLACE.search(lowered):
            # Small models turn this into the literal text "web_search",
            # which a TTS then reads as "web underscore search". The answer
            # is a fact about the chain, not a generation task.
            answer = "Ja, ich kann im Internet suchen. Was möchtest du wissen?"
            rounds = {"buf": "", "text": "", "said": False, "first_audio": None}
            counter = [0]
            self.say(conn, answer, rounds, counter, t_start)
            return answer, rounds["first_audio"]
        if capability_only:
            # "Kannst du im Internet recherchieren?" asks about abilities,
            # not for a search. A forced tool there costs 45 s and lies.
            # Some chat templates reject a second system turn, especially
            # after the user turn. Put the instruction into the one system
            # prompt that is already at the front.
            messages[0]["content"] += (
                "\n\nDas ist eine Frage nach deinen Fähigkeiten. Antworte "
                "kurz, was du grundsätzlich kannst, ohne ein Werkzeug "
                "aufzurufen oder anzukündigen.")
            body = {"model": self.model, "messages": messages,
                    "max_tokens": int(os.environ.get("CHAIN_MAX_TOKENS", "320")),
                    "temperature": float(os.environ.get("CHAIN_TEMPERATURE", "0.0")),
                    "stream": True}
        else:
            body = {"model": self.model, "messages": messages,
                    "max_tokens": int(os.environ.get("CHAIN_MAX_TOKENS", "320")),
                    "temperature": float(os.environ.get("CHAIN_TEMPERATURE", "0.0")),
                    "stream": True,
                    "tools": TOOL_SCHEMAS,
                    "tool_choice": ({"type": "function", "function": {"name": forced}}
                                    if forced else "auto")}
        rounds = {"buf": "", "text": "", "said": False, "first_audio": None}
        counter = [0]
        direct_query = search_query_from_request(heard) if forced == "web_search" else ""
        if direct_query and self._is_web_request(lowered):
            # The user already dictated the search. Do not spend a 9B tool
            # round translating their sentence into the same call we can
            # make deterministically; speak the network filler, search, and
            # spend the model's time only on the answer.
            tool_call = {
                "id": "voice-direct-search",
                "type": "function",
                "function": {"name": "web_search",
                             "arguments": json.dumps({"query": direct_query,
                                                      "max_results": 5})},
            }
            messages.append({"role": "assistant", "content": None,
                             "tool_calls": [tool_call]})
            self.say(conn, "Ich schaue kurz im Netz.", rounds, counter, t_start,
                     record=False)
            messages.append({
                "role": "tool", "tool_call_id": tool_call["id"],
                "content": self.run_tool("web_search", {"query": direct_query,
                                                         "max_results": 5})})
            logger.info("tools: web_search (direct query)")
            body.pop("tools", None)
            body.pop("tool_choice", None)
            body["max_tokens"] = min(
                int(os.environ.get("CHAIN_MAX_TOKENS", "320")), FINAL_MAX_TOKENS)
            # No tool-decision round: the direct result is in the messages.
            self._stream_round(conn, body, rounds, counter, t_start)
            return rounds["text"].strip(), rounds["first_audio"]
        elif forced:
            # A forced call needs its JSON, not a paragraph beforehand.
            body["max_tokens"] = min(int(body["max_tokens"]), TOOL_CALL_MAX_TOKENS)
        for _round in range(4):
            announced = []

            def announce_tool(call, announced=announced):
                name = (call.get("function") or {}).get("name", "")
                if name in ("web_search", "web_fetch") and not announced:
                    # Spoken once, after the model has committed to the real
                    # call. It is stage direction and stays out of the answer.
                    self.say(conn, "Ich schaue kurz im Netz.", rounds, counter, t_start,
                             record=False)
                    announced.append(name)

            content, calls = self._stream_round(
                conn, body, rounds, counter, t_start, on_tool=announce_tool)
            if not calls:
                return rounds["text"].strip(), rounds["first_audio"]
            messages.append({"role": "assistant", "content": content or None,
                             "tool_calls": calls})
            names = []
            for call in calls:
                function = call.get("function") or {}
                try:
                    args = json.loads(function.get("arguments") or "{}")
                except ValueError:
                    args = {}
                name = function.get("name", "")
                names.append(name or "?")
                if name == "web_search" and not str(args.get("query", "")).strip():
                    # A forced tool is our decision; make sure the call also
                    # carries the topic instead of searching for nothing.
                    args["query"] = search_query_from_request(heard)
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""),
                                 "content": self.run_tool(name, args)})
            logger.info("tools: %s", ", ".join(names))
            # the tool menu CLOSES after its round: field-tested, a 9b left
            # in "auto" went note_list→note_write→note_write through an
            # internet question — 45 s of tool shopping on a voice channel.
            body.pop("tools", None)
            body.pop("tool_choice", None)
            body["max_tokens"] = min(
                int(os.environ.get("CHAIN_MAX_TOKENS", "320")), FINAL_MAX_TOKENS)
        return rounds["text"].strip(), rounds["first_audio"]

    def _stream_round(self, conn, body: dict, rounds: dict, counter: list, t_start,
                      on_tool=None):
        """One SSE round. A non-event reply (older engine behind the gate)
        degrades to the old one-shot path instead of breaking the voice.

        ``on_tool`` is called for each assembled call before execution. The
        network filler waits for that moment: in the field the model's tool
        round itself took ~9 s, so speaking "Ich schaue ..." before the call
        left the user listening to silence all over again.
        """
        request = urllib.request.Request(
            self.chat_url, data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=90.0) as response:
            ctype = response.headers.get("Content-Type", "")
            if "text/event-stream" not in ctype:
                obj = json.loads(response.read())
                message = (obj.get("choices") or [{}])[0].get("message") or {}
                text = (message.get("content") or "")
                calls = message.get("tool_calls") or []
                # a tool-choice round may carry "Gerne, ich suche …" beside
                # the real call. Speaking it before the filler produces two
                # competing announcements; only the tool round is silent.
                if text and not calls:
                    self.say(conn, text, rounds, counter, t_start)
                for call in calls:
                    if on_tool:
                        on_tool(call)
                return text, calls
            parts = []
            by_index = {}
            # A forced tool can be followed by a natural sentence in the
            # same response. Hold that text back until we know whether this
            # round actually called a tool; otherwise the mouth would promise
            # a search before the tool has even run.
            hold_text = "tool_choice" in body or bool(body.get("tools"))
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                delta = ((obj.get("choices") or [{}])[0].get("delta")) or {}
                frag = delta.get("content")
                if frag:
                    parts.append(frag)
                    if not hold_text:
                        rounds["buf"] += frag
                        self.pump_sentences(conn, rounds, counter, t_start, final=False)
                for call in delta.get("tool_calls") or []:
                    slot = by_index.setdefault(call.get("index", 0),
                                               {"id": "", "type": "function",
                                                "function": {"name": "", "arguments": ""}})
                    if call.get("id"):
                        slot["id"] = call["id"]
                    fn = call.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]
            calls = [by_index[k] for k in sorted(by_index)]
            if calls:
                # The tool wins. Any prose streamed beside its call was a
                # preamble/announcement and must stay out of the mouth;
                # on_tool supplies the one honest stage direction instead.
                for call in calls:
                    if on_tool:
                        on_tool(call)
            else:
                if hold_text:
                    rounds["buf"] += "".join(parts)
                self.pump_sentences(conn, rounds, counter, t_start, final=True)
        return "".join(parts), calls

    SENTENCE_END = re.compile(r"(?<=[.!?…])[\"\"')\]]*\s+")

    def pump_sentences(self, conn, rounds, counter, t_start, final):
        """Speak every sentence the buffer has closed; keep the open tail.
        (A full stop inside '3.5 Zimmer' can still cut early — speech
        forgives that, a wedged mouth does not.)"""
        pieces = self.SENTENCE_END.split(rounds["buf"])
        rest = pieces.pop()
        if final and rest.strip():
            pieces.append(rest)
            rest = ""
        for piece in pieces:
            self.say(conn, piece, rounds, counter, t_start)
        rounds["buf"] = rest

    @staticmethod
    def spoken_text(text: str) -> str:
        """What a mouth can say: no markdown, no emoji. (A reply of
        "🍅📝" once wedged the whole turn behind a TTS timeout.)"""
        text = re.sub(r"[*_#`>|]", " ", text)
        text = "".join(ch for ch in text if ord(ch) < 0x2500 or ch == "€")
        return re.sub(r"\s+", " ", text).strip()

    def say(self, conn, sentence: str, rounds: dict, counter: list, t_start,
            record: bool = True) -> None:
        text = self.spoken_text(sentence)
        if not text or not re.search(r"[0-9A-Za-zÄÖÜäöüß]", text):
            return                                  # nothing a mouth can say
        prefix = b" " if rounds["said"] else b""
        # The mouth delivered it; the ANSWER must learn it too. rounds["text"]
        # feeds history, the echo window and the turn log. Stage directions
        # ("Ich schaue kurz im Netz.") must not become part of that answer:
        # otherwise Günther remembers announcing a search as his reply.
        if record:
            rounds["text"] = (rounds["text"] + " " + text) if rounds["said"] else text
        rounds["said"] = True
        self.send(conn, TEXT, prefix + text.encode("utf-8"))
        raw = post_bytes(self.tts_url,
                         json.dumps({"text": text, "voice": self.voice}).encode("utf-8"),
                         "application/json", 30.0)
        pcm, rate = wav_pcm16(raw)
        float_bytes = resample_to_48k(pcm, rate)
        stride = FRAME_SAMPLES * 4
        for offset in range(0, len(float_bytes), stride):
            chunk = float_bytes[offset:offset + stride]
            try:
                self.send(conn, FRAME, struct.pack("<If", counter[0], STEP_MS) + chunk)
            except OSError:
                raise ClientGone()                   # the room emptied; stop talking
            counter[0] += 1
            if rounds["first_audio"] is None:
                rounds["first_audio"] = time.monotonic() - t_start
            time.sleep(SEND_PACE)


def _release_grant_on_signal(server, signum, frame):
    """A killed chain must not steal the household's one voice slot for the
    grant's whole life — its first deployment proved the need twice: the
    function had been lost in a refactor and the NameError leaked a grant."""
    try:
        if server.active_grant is not None:
            server.active_grant.end()
            logger.info("grant released on signal %s", signum)
    finally:
        raise SystemExit(0)


def serve_forever(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    import atexit
    # whoever ends us (signal, exception, the friendlier SystemExit), the
    # socket file must not outlive the listener — a corpse in the path is
    # how a readiness check starts a war with pkill (2026-12-02)
    atexit.register(lambda: os.path.exists(path) and os.unlink(path))
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(path)
    listener.listen(1)
    server = ChainServer(path)
    import signal as _signal
    import threading as _threading
    if _threading.current_thread() is _threading.main_thread():
        # a library caller running the server on a worker thread gets the
        # socket without the signal rights (ValueError guard, probe runs)
        for _sig in (_signal.SIGTERM, _signal.SIGINT):
            _signal.signal(_sig, lambda num, frame: _release_grant_on_signal(server, num, frame))
    logger.info("chain listening on %s (brain %s via %s, ear %s)",
                path, server.model, server.chat_url, server.asr_mode)
    if server.asr_mode == "local":
        # pay the cold-start (model load + warm-up) at boot, not inside the
        # user's first turn — measured 2.56 s vs 0.5 s when it was pre-paid
        threading.Thread(target=server.ear._ensure, daemon=True).start()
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
