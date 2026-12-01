"""Tests for the split chain: pure helpers and the socket framing.

The chain's parts (ASR/brain/TTS workers) live on other hosts; what must be
right here is the conversion between the client's 48 kHz float world and the
workers' PCM, and the byte protocol the Swift client speaks.
"""

import array
import socket
import struct
import unittest

from haru_mlx import chain


def floats(values):
    a = array.array("f")
    a.extend(values)
    return a.tobytes()


def shorts(values):
    a = array.array("h")
    a.extend(values)
    return a.tobytes()


class PcmTests(unittest.TestCase):
    def test_clamp_and_scale(self):
        out = array.array("h")
        out.frombytes(chain.pcm16_from_float32(floats([0.5, -0.5, 2.0, -2.0])))
        self.assertEqual(list(out), [16383, -16383, 32767, -32767])

    def test_wav_round_trip(self):
        pcm = shorts([1, -2, 32767, -32768, 0])
        raw = chain.wav_bytes(pcm, 16000)
        back, rate = chain.wav_pcm16(raw)
        self.assertEqual(back, pcm)
        self.assertEqual(rate, 16000)

    def test_wav_rejects_stereo(self):
        with self.assertRaises(chain.WorkerError):
            bad = chain.wav_bytes(shorts([0] * 8), 16000)
            # rebuild as stereo 16-bit
            import io, wave
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setnchannels(2); w.setsampwidth(2); w.setframerate(16000)
                w.writeframes(shorts([0] * 8))
            chain.wav_pcm16(buf.getvalue())

    def test_downsample_boxcar_exact_ratio(self):
        out = array.array("h")
        out.frombytes(chain.downsample_int16(
            shorts([30, 33, 36, 300, 330, 360]), 48000, 16000))
        self.assertEqual(list(out), [33, 330])

    def test_downsample_rejects_odd_ratio(self):
        with self.assertRaises(chain.WorkerError):
            chain.downsample_int16(shorts([0] * 10), 48000, 22050)


class ResampleTests(unittest.TestCase):
    def test_upsample_keeps_both_halves_real(self):
        """Regression: an inverted factor once filled the 2nd half with DC."""
        ramp = shorts(list(range(0, 100)))  # int16 bytes directly
        up = array.array("f")
        up.frombytes(chain.resample_to_48k(ramp, 24000))
        self.assertEqual(len(up), 200)
        # every destination sample must lie inside the source's value range
        self.assertTrue(all(-0.001 <= v <= 100 / 32767 + 0.001 for v in up))
        # the second half may not freeze (the old bug): it keeps rising
        second = [v for v in up[100:]]
        self.assertGreater(second[-1], second[0])

    def test_native_rate_is_untouched(self):
        pcm = shorts([5, 6, 7])
        self.assertEqual(chain.resample_to_48k(pcm, 48000), pcm)


class ToolIntentTests(unittest.TestCase):
    def setUp(self):
        self.server = chain.ChainServer("/unused")

    def test_schreib_forces_note_tool(self):
        self.assertEqual(self.server._forced_tool("schreib in die notiz x"), "note_write")

    def test_merk_dir_forces_memory_not_note(self):
        # "merk dir" is memory even though no note verb appears
        self.assertEqual(self.server._forced_tool("merk dir das"), "memory_save")

    def test_plain_greeting_forces_nothing(self):
        self.assertEqual(self.server._forced_tool("guten morgen"), "")

    def test_spoken_text_strips_emoji_and_markdown(self):
        raw = "Gemerkt! 🍅📝 **wichtig** _hier_"
        clean = chain.ChainServer.spoken_text(raw)
        self.assertNotIn("\U0001F345", clean)
        self.assertNotIn("*", clean)
        self.assertIn("Gemerkt", clean)


class SentencePumpTests(unittest.TestCase):
    """The streaming split: closed sentences go to the mouth, the open
    tail waits. Pure regex behaviour, no sockets involved."""

    def split(self, buf):
        return chain.ChainServer.SENTENCE_END.split(buf)

    def test_closed_sentences_split_open_tail_stays(self):
        pieces = self.split("Der rote Planet ist Mars. Er he")
        self.assertEqual(pieces[0], "Der rote Planet ist Mars.")
        self.assertTrue(pieces[-1].startswith("Er he"))

    def test_incomplete_sentence_is_one_piece(self):
        self.assertEqual(len(self.split("noch ganz ohne punkt")), 1)

    def test_question_and_exclamation_close_sentences(self):
        pieces = self.split("Wie geht es dir? Gut! Weiter")
        self.assertEqual(len(pieces), 3)
        self.assertTrue(pieces[-1].startswith("Weiter"))


class FramingTests(unittest.TestCase):
    def test_socketpair_round_trip(self):
        a, b = socket.socketpair()
        try:
            server = chain.ChainServer("")
            server.send_json(a, chain.HELLO, {"frame_samples": 4800, "step_ms": 100.0})
            kind, payload = server.read_message(b)
            self.assertEqual(kind, chain.HELLO)
            self.assertEqual(struct.unpack("<If", payload[:8]) if kind == chain.FRAME
                             else __import__("json").loads(payload),
                             {"frame_samples": 4800, "step_ms": 100.0})
        finally:
            a.close(); b.close()


if __name__ == "__main__":
    unittest.main()
