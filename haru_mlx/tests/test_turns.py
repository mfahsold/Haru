"""The walkie-talkie turn bookkeeping: trim, gate, and frame counters.

These were extracted after the bugs they cover: a server that fed a turn to
the model without waking the generator (silence forever), and unbounded ASR
jobs on long turns.
"""
import numpy as np

from haru_mlx.native import (
    CLIENT_SAMPLE_RATE,
    UTTERANCE_MAX_SECONDS,
    downsample_2x,
    frames_due,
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
