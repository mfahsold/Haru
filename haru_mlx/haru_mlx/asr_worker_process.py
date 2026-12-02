"""Stand-alone ASR worker: one process so Parakeet cannot freeze the frame loop.

Running Parakeet inside haru_mlx.haru_server looked free and was not: its
generate loop evaluates MLX arrays under the GIL, and the Haru worker thread
starved — measured as a 13 s stall in the middle of a live conversation
(2026-11-30, this host). In its own process the audio pipeline keeps its
CPU and Metal schedules to itself; a slow transcription can only make the
transcript late, never the audio stutter.

Protocol on stdin/stdout, one job at a time (the caller holds the lock):

    in   u32 LE byte length, then that many little-endian float32 mono
         samples at 48 kHz
    out  one JSON line: {"text": "..."}; the first line after startup is
         {"ok": true} once the model is loaded

Started by haru_mlx.haru_server.Transcriber; runnable by hand for debugging:

    python -m haru_mlx.asr_worker_process <utterance.raw
"""

from __future__ import annotations

import json
import struct
import sys

SAMPLE_RATE = 48_000
TARGET_RATE = 16_000
import os

# Backend selection lives in the environment, not in a dependency tree:
# parakeet (default) is the English-tuned 0.6B this repo shipped with;
# qwen3 is the multilingual 1.7B (30+ languages, "de" included) reached
# through mlx-audio -- any interpreter that has mlx_audio installed,
# pointed at with HARU_ASR_PYTHON on the spawn side.
BACKEND = os.environ.get("HARU_ASR_BACKEND", "parakeet")
DEFAULT_REPOS = {
    "parakeet": "mlx-community/parakeet-tdt-0.6b-v3",
    "qwen3": "mlx-community/Qwen3-ASR-1.7B-8bit",
}
REPO = os.environ.get("HARU_ASR_REPO") or DEFAULT_REPOS.get(
    BACKEND, DEFAULT_REPOS["parakeet"])
LANGUAGE = os.environ.get("HARU_ASR_LANG", "").strip()


def read_exactly(stream, count):
    buf = b""
    while len(buf) < count:
        chunk = stream.read(count - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def downsample(pcm, model_hop):
    """48 kHz -> 16 kHz by linear interpolation (matches the old in-process path)."""
    import numpy as np
    n_out = max(model_hop, int(round(len(pcm) * TARGET_RATE / SAMPLE_RATE)))
    pos = np.linspace(0.0, max(0, len(pcm) - 1), n_out)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, len(pcm) - 1)
    frac = (pos - i0).astype(np.float32)
    return pcm[i0] * (1.0 - frac) + pcm[i1] * frac


def set_qos(cls=0x19):  # QOS_CLASS_UTILITY: Haru's frame loop outranks us
    """Lower this process's scheduling class so GPU/CPU work cannot stall
    the live model. Utility, not background: ASR must still make progress."""
    import ctypes
    try:
        libc = ctypes.CDLL(None)
        libc.pthread_set_qos_class_self_np(ctypes.c_int(cls), 0)
    except (OSError, AttributeError):
        pass


import mlx.core as _mx

if os.environ.get("HARU_ASR_CPU", "") == "1":
    # Opt-in only: Parakeet on CPU returns empty text (measured 2026-12-01),
    # and the qwen3 backend on CPU needs minutes per utterance. On the GPU the
    # transcription costs the realtime model a bounded slice per turn —
    # bounded because the upstream server trims utterances to UTTERANCE_MAX_SECONDS.
    _mx.set_default_device(_mx.cpu)


def transcriber():
    """One callable float32-48k -> text, chosen by HARU_ASR_BACKEND."""
    if BACKEND == "qwen3":
        from mlx_audio.stt import load
        model = load(REPO)
        language = LANGUAGE or None

        def say(pcm):
            audio = downsample(pcm, TARGET_RATE).astype("float32")
            return model.generate([audio], language=language)[0].text
        return say

    from parakeet_mlx import from_pretrained
    from parakeet_mlx.audio import get_logmel
    import mlx.core as mx
    model = from_pretrained(REPO)

    def say(pcm):
        audio = downsample(pcm, model.preprocessor_config.hop_length)
        mel = get_logmel(mx.array(audio), model.preprocessor_config)
        return model.generate(mel)[0].text
    return say


def main(argv=None):
    set_qos()
    import time
    import numpy as np
    say = transcriber()
    # The first generate of a process pays kernel compilation and GPU
    # allocation: measured 2.00 s cold vs 0.43 s warm in isolation, and
    # 12 s for the first turn of a live session (2026-12-01) where the
    # resident model and other tenants share the device. Pay it now on
    # silence — before {"ok": true} — so the conversation's first turn
    # is warm like every later one.
    warmup_started = time.perf_counter()
    try:
        say(np.zeros(int(0.3 * 48_000), dtype=np.float32))
    except Exception as error:  # a warm-up must never block readiness
        sys.stderr.write("asr_worker: warm-up %r\n" % (error,))
    sys.stderr.write("asr_worker: warm-up %.2f s\n"
                     % (time.perf_counter() - warmup_started))
    sys.stdout.write(json.dumps({"ok": True}) + "\n")
    sys.stdout.flush()

    stdin = sys.stdin.buffer
    stdout = sys.stdout
    while True:
        head = read_exactly(stdin, 4)
        if head is None:
            return 0  # the server closed the pipe: exit quietly
        (length,) = struct.unpack("<I", head)
        raw = read_exactly(stdin, length)
        if raw is None:
            return 0
        # a WebSocket client can send an empty/no-frame utterance; keep the
        # worker alive instead of dying on a numpy shape error.
        if not raw:
            text = ""
        else:
            try:
                pcm = np.frombuffer(raw, dtype="<f4")
                text = (say(pcm) or "").strip()
            except Exception as error:  # never take the conversation down with us
                sys.stderr.write("asr_worker: %r\n" % (error,))
                text = ""
        stdout.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
        stdout.flush()


if __name__ == "__main__":
    sys.exit(main())
