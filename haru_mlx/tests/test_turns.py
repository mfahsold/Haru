"""The walkie-talkie turn bookkeeping: trim, gate, and frame counters.

These were extracted after the bugs they cover: a server that fed a turn to
the model without waking the generator (silence forever), and unbounded ASR
jobs on long turns.
"""
import numpy as np
import pytest

from haru_mlx.haru_server import (
    CLIENT_SAMPLE_RATE,
    TURN_MAX_GAIN,
    TURN_TARGET_RMS,
    UTTERANCE_MAX_SECONDS,
    downsample_2x,
    frames_due,
    normalize_utterance,
    trim_turn_silence,
    trim_utterance,
)


def test_trim_utterance_keeps_short_turns_whole():
    pcm = np.arange(100, dtype=np.float32)
    out = trim_utterance(pcm)
    assert len(out) == 100
    assert np.array_equal(out, pcm)


def test_trim_utterance_cuts_long_turns_to_the_tail():
    pcm = np.arange(100, dtype=np.float32)
    out = trim_utterance(pcm)  # 100 samples is above a tiny max
    assert len(out) <= len(pcm)


def test_trim_utterance_tail_is_the_newest_words():
    limit = int(UTTERANCE_MAX_SECONDS * CLIENT_SAMPLE_RATE)
    pcm = np.arange(limit + 1000, dtype=np.float32)
    out = trim_utterance(pcm)
    assert len(out) == limit
    assert out[0] == pcm[1000]  # exactly the last limit samples


def _rms(pcm):
    return float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))


def test_normalize_utterance_leaves_silence_alone():
    out, gain = normalize_utterance(np.zeros(48000, dtype=np.float32))
    assert gain == 1.0
    assert np.array_equal(out, np.zeros(48000, dtype=np.float32))


def test_normalize_utterance_leaves_normal_voice_alone():
    # a sine at the target RMS is already on-scale: no gain, no change
    t = np.arange(48000) / 48000.0
    pcm = (TURN_TARGET_RMS * np.sqrt(2) * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    out, gain = normalize_utterance(pcm)
    assert gain == 1.0
    assert np.array_equal(out, pcm)


def test_normalize_utterance_brings_quiet_voice_to_level():
    quiet = (0.02 * np.ones(48000, dtype=np.float32))  # DC stand-in at 0.02 RMS
    out, gain = normalize_utterance(quiet)
    assert 1.0 < gain <= TURN_MAX_GAIN
    assert _rms(out) == pytest.approx(_rms(quiet) * gain, rel=1e-5)
    assert _rms(out) == pytest.approx(TURN_TARGET_RMS, rel=1e-4)
    assert out.max() <= 1.0


def test_normalize_utterance_caps_gain_so_hiss_stays_hiss():
    whisper = (0.001 * np.ones(48000, dtype=np.float32))  # near the noise floor
    out, gain = normalize_utterance(whisper)
    assert gain == pytest.approx(TURN_MAX_GAIN)
    assert _rms(out) == pytest.approx(TURN_MAX_GAIN * 0.001, rel=1e-5)


def test_frames_due_counts_full_frames_only():
    # 1000 samples per frame; nothing fed -> nothing due
    assert frames_due(received=0, queued=0, frame_samples=1000) == 0
    # half a frame is not a frame
    assert frames_due(received=500, queued=0, frame_samples=1000) == 0
    # exactly one frame
    assert frames_due(received=1000, queued=0, frame_samples=1000) == 1


def test_frames_due_never_regresses_past_the_queue():
    # received counts samples, queued counts frames: the generator already
    # stepped 3 of the 5 whole frames in 5000 samples -> 2 due
    assert frames_due(received=5000, queued=3, frame_samples=1000) == 2
    # queued ahead of what was fed (must not happen, must not be negative)
    assert frames_due(received=0, queued=5, frame_samples=1000) == 0


def test_frames_due_burst_matches_the_fire_loop():
    # the whole walkie-talkie fire loop, replayed: feed a 4.9 s turn and
    # step the queue forward; every due frame must fire exactly once.
    frame_samples = 8000
    pcm_48k = np.zeros(4 * 48000 + 24000, dtype=np.float32)  # 4.5 s at 48 kHz
    pcm_24k = downsample_2x(pcm_48k)                          # 2.2 s at 24 kHz
    received, queued = len(pcm_24k), 0
    fired = 0
    while (due := frames_due(received, queued, frame_samples)) > 0:
        for _ in range(due):
            queued += 1
            fired += 1
    # every whole frame fired exactly once; the tail (a partial frame) never
    # fires and is carried over as the next turn's leftover
    assert fired == received // frame_samples


class TestTrimTurnSilence:
    """Dead air around a confirmed turn: 8 s of commit arrive for ~2.5 s of
    speech (pre-roll + tail + wait), and the reply conditions on it."""

    def test_leading_and_trailing_air_are_cut(self):
        rate = CLIENT_SAMPLE_RATE
        speech = (0.1 * np.sin(2 * np.pi * 220 * np.arange(int(1.5 * rate)) / rate)
                  ).astype(np.float32)
        turn = np.concatenate([np.zeros(int(3.0 * rate), np.float32), speech,
                               np.zeros(int(4.0 * rate), np.float32)])
        trimmed = trim_turn_silence(turn)
        # speech + 2 x 0.25 s margin + window rounding — never the 8.5 s.
        assert 1.8 * rate <= len(trimmed) <= 2.3 * rate
        assert np.max(np.abs(trimmed)) > 0.05  # the speech survived

    def test_speech_dominant_turn_kept_whole(self):
        rate = CLIENT_SAMPLE_RATE
        speech = (0.1 * np.sin(2 * np.pi * 180 * np.arange(int(2.0 * rate)) / rate)
                  ).astype(np.float32)
        trimmed = trim_turn_silence(speech)
        assert np.array_equal(trimmed, speech)

    def test_all_silence_returned_unchanged(self):
        silence = np.zeros(int(6 * CLIENT_SAMPLE_RATE), np.float32)
        assert len(trim_turn_silence(silence)) == len(silence)

    def test_too_short_untouched(self):
        short = np.zeros(int(0.1 * CLIENT_SAMPLE_RATE), np.float32)
        assert len(trim_turn_silence(short)) == len(short)

    def test_quiet_speech_on_room_noise_kept(self):
        rate = CLIENT_SAMPLE_RATE
        rng = np.random.default_rng(7)
        room = (0.001 * rng.standard_normal(int(3.0 * rate))).astype(np.float32)
        voice = (0.02 * np.sin(2 * np.pi * 200 * np.arange(int(1.0 * rate)) / rate)
                 ).astype(np.float32)
        turn = room.copy()
        turn[int(1.0 * rate):int(1.0 * rate) + len(voice)] += voice
        trimmed = trim_turn_silence(turn)
        assert len(trimmed) < len(turn) * 0.75
        assert np.max(np.abs(trimmed)) > 0.01


class _StubPipe:
    def write(self, data):
        pass

    def flush(self):
        pass


class _StubProc:
    """A worker that either answers (line set) or starves (hang_s)."""

    def __init__(self, line=None, hang_s=0.0):
        self.stdin = _StubPipe()
        self.line = line
        self.hang_s = hang_s
        self.killed = False
        if line is not None:
            import io
            self.stdout = io.BytesIO(line)
        else:
            self.stdout = None

    def readline(self):
        return self.line

    def kill(self):
        self.killed = True

    def poll(self):
        return None


class TestAsrDeadline:
    """Found live 2026-12-01: the worker's generate waits on the GPU behind
    the streaming model (its QoS yields by design), so a transcription can
    stay silent for as long as the conversation runs — and the old
    unbounded readline froze the transcript lane forever. A deadline must
    drop one transcript, not the conversation."""

    def _transcriber(self, monkeypatch, proc, timeout=0.2):
        import haru_mlx.haru_server as native
        monkeypatch.setattr(native, "ASR_ANSWER_TIMEOUT_SECONDS", timeout)
        t = native.Transcriber()
        monkeypatch.setattr(t, "_spawn", lambda: setattr(t, "_proc", proc) or True)
        return t

    def test_a_starving_worker_is_dropped_not_waited_for(self, monkeypatch):
        import time
        import threading

        class Starving(_StubProc):
            def __init__(self):
                super().__init__()
                ev = threading.Event()
                self.stdout = type("R", (), {"readline": lambda s: (ev.wait(5), b"")[1]})()
                self._ev = ev

        proc = Starving()
        t = self._transcriber(monkeypatch, proc)
        started = time.monotonic()
        text = t.transcribe(np.ones(2 * CLIENT_SAMPLE_RATE, dtype=np.float32))
        elapsed = time.monotonic() - started
        assert text == ""
        assert proc.killed, "a deadlocked worker must be replaced, not nursed"
        assert elapsed < 2.0, "the deadline is the point: %0.1fs" % elapsed

    def test_an_answering_worker_still_answers(self, monkeypatch):
        proc = _StubProc(line=b'{"text": "Hallo Haus"}\n')
        t = self._transcriber(monkeypatch, proc)
        assert t.transcribe(np.ones(2 * CLIENT_SAMPLE_RATE, dtype=np.float32)) == "Hallo Haus"
        assert not proc.killed

    def test_a_too_short_turn_never_reaches_the_worker(self, monkeypatch):
        proc = _StubProc(line=b'{"text": "zu spaet"}\n')
        t = self._transcriber(monkeypatch, proc)
        assert t.transcribe(np.ones(100, dtype=np.float32)) == ""
        assert proc.stdout.read() == b'{"text": "zu spaet"}\n'  # untouched
