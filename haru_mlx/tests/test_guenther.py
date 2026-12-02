"""Tests for the split chain: pure helpers and the socket framing.

The chain's parts (ASR/brain/TTS workers) live on other hosts; what must be
right here is the conversion between the client's 48 kHz float world and the
workers' PCM, and the byte protocol the Swift client speaks.
"""

import array
import socket
import struct
import unittest

from haru_mlx import guenther as chain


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

    def test_power_beats_web_for_energy_question(self):
        self.assertEqual(self.server._forced_tool("wie viel überschuss haben wir"),
                         "power_status")
        self.assertEqual(self.server._forced_tool("wie viele einwohner hat hamburg"),
                         "web_search")

    def test_kitchen_word_is_a_search_word(self):
        self.assertEqual(chain.search_query("  Balkonsola  800 Watt Einspeisu "),
                         "Balkonkraftwerk 800 Watt Einspeisung")
        self.assertEqual(chain.search_query("Balkonkraftwerk 800 Watt"),
                         "Balkonkraftwerk 800 Watt")

    def test_spoken_text_strips_emoji_and_markdown(self):
        raw = "Gemerkt! 🍅📝 **wichtig** _hier_"
        clean = chain.ChainServer.spoken_text(raw)
        self.assertNotIn("\U0001F345", clean)
        self.assertNotIn("*", clean)
        self.assertIn("Gemerkt", clean)


class SearchQueryFromRequestTests(unittest.TestCase):
    def test_topic_survives_the_polite_wrapper(self):
        self.assertEqual(
            chain.search_query_from_request(
                "Kannst du recherchieren, was es für Weihnachtsmärkte in Hamburg gibt?"),
            "Weihnachtsmärkte Hamburg")
        self.assertEqual(
            chain.search_query(
                chain.search_query_from_request(
                    "kannst du im internet nach informationen zur balkonsola suchen?")),
            "Balkonkraftwerk")
        self.assertEqual(
            chain.search_query_from_request(
                "Kannst du im Internet nach Weihnachtsmärkten in Hamburg 2026 suchen?"),
            "Weihnachtsmärkten Hamburg 2026")

    def test_elliptical_order_has_no_fake_topic(self):
        self.assertEqual(chain.search_query_from_request(
            "Kannst du etwas im Internet?"), "")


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


class FieldBugRegressionTests(unittest.TestCase):
    """Four bugs one kitchen-sink session found on 2026-12-02 — each had
    looked fine in scripted tests, so each gets its pinned answer here."""

    def setUp(self):
        self.server = chain.ChainServer("/unused")

    def test_signal_handler_function_exists(self):
        # a refactor had deleted it: the NameError leaked the voice grant
        self.assertTrue(callable(chain._release_grant_on_signal))

    def test_capability_question_is_not_a_search(self):
        self.assertTrue(self.server._is_capability_question(
            "kannst du im internet recherchieren günter"))
        self.assertTrue(self.server._is_capability_question(
            "welche aufgaben kannst du denn schon übernehmen"))
        self.assertFalse(self.server._is_capability_question(
            "such im web wer kanzler ist"))

    def test_elliptical_internet_request_reaches_the_tool(self):
        # field bug: "Kannst du etwas im Internet?" was treated as smalltalk
        # and the model could only ANNOUNCE a search it never made
        for text in (
            "ja. ich muss ihm mal was sagen. kannst du etwas im internet?",
            "kannst du was im internet?",
            "kannst du im internet nach informationen zur balkonsola suchen?",
            "könntest du das im netz rausfinden?",
            "kannst du mir im web was suchen?",
        ):
            self.assertTrue(self.server._is_web_request(text), text)
            self.assertEqual(self.server._tool_for_turn(text), "web_search", text)

    def test_research_question_without_the_word_internet_still_searches(self):
        # field log 2026-12-02: this exact sentence reached the capability
        # branch and was answered from memory instead of with a web search
        for text in (
            "kannst du recherchieren, was es für weihnachtsmärkte in hamburg gibt?",
            "kannst du nach weihnachtsmärkten in hamburg suchen?",
            "kannst du herausfinden, wie viele weihnachtsmärkte es in hamburg gibt?",
        ):
            self.assertTrue(self.server._is_web_request(text), text)
            self.assertEqual(self.server._tool_for_turn(text), "web_search", text)

    def test_bare_can_you_search_is_still_a_capability_question(self):
        for text in ("kannst du suchen?", "kannst du mal suchen?",
                     "kannst du im internet recherchieren?",
                     "kannst du im netz suchen?"):
            self.assertFalse(self.server._is_web_request(text), text)
            self.assertEqual(self.server._tool_for_turn(text), "", text)

    def test_direct_search_skips_tool_decision_round(self):
        # A clearly spelled-out web order should not need a 9B round trip to
        # produce the same JSON we already know how to construct.
        server = self.server if hasattr(self, "server") else chain.ChainServer("/unused")
        spoken, calls, bodies = [], [], []
        def fake_say(conn, text, rounds, counter, t_start, record=True):
            spoken.append((text, record))
            if record:
                rounds["text"] = (rounds["text"] + " " + text).strip()
        server.say = fake_say
        server.run_tool = lambda name, args: calls.append((name, args)) or "treffer"
        def fake_stream(conn, body, rounds, counter, t_start, on_tool=None):
            bodies.append(body)
            rounds["text"] = "Es gibt viele Märkte."
            return rounds["text"], []
        server._stream_round = fake_stream
        answer, _ = server.think_speak(
            None, "Kannst du recherchieren, was es für Weihnachtsmärkte in Hamburg gibt?", 0.0)
        self.assertEqual(calls, [("web_search", {"query": "Weihnachtsmärkte Hamburg",
                                                 "max_results": 5})])
        self.assertIn(("Ich schaue kurz im Netz.", False), spoken)
        self.assertEqual(bodies[0]["messages"][-1]["role"], "tool")
        self.assertNotIn("tools", bodies[0])
        self.assertIn("Es gibt", answer)
        self.assertNotIn("Ich schaue", answer)

    def test_real_capability_question_stays_cheap(self):
        for text in (
            "kannst du im internet recherchieren?",
            "kannst du im netz suchen?",
            "was kannst du im internet?",
            "kannst du mir im internet helfen?",
        ):
            self.assertTrue(self.server._is_web_request(text) is False, text)
            self.assertEqual(self.server._tool_for_turn(text), "", text)

    def test_actual_search_order_is_not_a_capability_question(self):
        self.assertEqual(self.server._tool_for_turn(
            "kannst du im internet nach balkonsola 800 watt suchen"),
            "web_search")
        self.assertFalse(self.server._is_capability_question(
            "such im internet nach dem wetter"))

    def test_forced_tool_after_internet_capability_phrase(self):
        self.assertEqual(self.server._tool_for_turn(
            "ja. ich muss ihm mal was sagen. kannst du etwas im internet?"),
            "web_search")

    def test_polite_order_beats_capability_guard(self):
        # field lesson: "Kannst du dir merken…" is an ORDER, not smalltalk
        low = "kannst du dir merken, dass ich testfahrer heiße"
        forced = next((tool for verbs, tool in chain.ChainServer.STRONG_INTENTS
                       if any(v in low for v in verbs)), "")
        self.assertEqual(forced, "memory_save")
        self.assertTrue(chain.ChainServer._is_capability_question(low))  # guard fires too...
        # ...and think_speak lets the strong intent win (visible in wiring test)

    def test_capability_beats_forcing_order(self):
        # "suchen" alone forces; the capability guard in front answers first
        self.assertEqual(self.server._forced_tool("such im web nach wetter"), "web_search")
        self.assertTrue(self.server._is_capability_question(
            "kannst du im netz suchen"))   # think_speak: no tools branch

    def test_echo_window_drops_same_answered_text_only(self):
        now = 1000.0
        self.server._last_answered = ("wie viel überschuuss", now)
        self.assertTrue(self.server._should_drop_duplicate("wie viel überschuuss", now + 3))
        self.assertFalse(self.server._should_drop_duplicate("wie viel überschuuss", now + 12))
        self.assertFalse(self.server._should_drop_duplicate("andere frage", now + 3))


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


class SessionRobustnessTests(unittest.TestCase):
    """Regressions the 2026-12-02 model A/B probe exposed."""

    def test_empty_audio_does_not_kill_worker_contract(self):
        import inspect
        from haru_mlx import asr_worker_process as asr_worker
        source = inspect.getsource(asr_worker.main)
        self.assertIn("if not raw:", source)
        self.assertLess(source.index("if not raw:"),
                        source.index("np.frombuffer"))

    def test_persona_forbids_invented_research(self):
        self.assertIn("ohne Werkzeugaufruf", chain.PERSONA)
        self.assertIn("keine", chain.PERSONA)
        self.assertIn("Recherche", chain.PERSONA)

    def test_temperature_is_explicitly_forwarded(self):
        import io, json
        from unittest import mock
        captured = {}
        class FakeResponse(io.BytesIO):
            headers = {"Content-Type": "application/json"}
            def __enter__(self): return self
            def __exit__(self, *args): return False
        def fake_urlopen(request, timeout=0):
            captured.update(json.loads(request.data))
            return FakeResponse(json.dumps({
                "choices": [{"message": {"content": ""}}]
            }).encode())
        server = chain.ChainServer("/unused")
        rounds = {"buf": "", "text": "", "said": False, "first_audio": None}
        with mock.patch("urllib.request.urlopen", fake_urlopen):
            server._stream_round(None, {"model": "probe", "messages": [],
                                       "temperature": 0.0}, rounds, [0], 0.0)
        self.assertEqual(captured["temperature"], 0.0)

    def test_tool_round_does_not_speak_the_announcement(self):
        import io, json
        from unittest import mock
        call = {"id": "x", "type": "function", "function": {
            "name": "web_search", "arguments": "{\"query\": \"Balkonsola\"}"}}
        body = {"choices": [{"message": {
            "content": "Gerne! Ich suche im Internet.", "tool_calls": [call]}}]}
        class FakeResponse(io.BytesIO):
            headers = {"Content-Type": "application/json"}
            def __enter__(self): return self
            def __exit__(self, *args): return False
        spoken = []
        server = chain.ChainServer("/unused")
        server.say = lambda conn, text, *args, **kwargs: spoken.append(text)
        rounds = {"buf": "", "text": "", "said": False, "first_audio": None}
        with mock.patch("urllib.request.urlopen",
                        return_value=FakeResponse(json.dumps(body).encode())):
            content, calls = server._stream_round(
                None, {"tool_choice": {"type": "function",
                                       "function": {"name": "web_search"}}},
                rounds, [0], 0.0)
        self.assertIn("Ich suche", content)
        self.assertEqual(calls[0]["function"]["name"], "web_search")
        self.assertEqual(spoken, [])

    def test_web_capability_does_not_leak_tool_names_into_speech(self):
        spoken = []
        server = chain.ChainServer("/unused")
        server.say = lambda conn, text, *args, **kwargs: spoken.append(text)
        answer, _ = server.think_speak(None, "Kannst du im Internet recherchieren?", 0.0)
        self.assertEqual(answer, "Ja, ich kann im Internet suchen. Was möchtest du wissen?")
        self.assertEqual(spoken, [answer])
        self.assertNotIn("web_search", answer)

    def test_streaming_tool_round_holds_its_announcement(self):
        import io
        from unittest import mock
        events = [
            b'data: {"choices":[{"delta":{"content":"Gerne! "}}]}\n',
            b'data: {"choices":[{"delta":{"content":"Ich suche.",'
            b'"tool_calls":[{"index":0,"id":"x","function":'
            b'{"name":"web_search","arguments":"{}"}}]}}]}\n',
            b'data: [DONE]\n',
        ]
        class FakeResponse(io.BytesIO):
            headers = {"Content-Type": "text/event-stream"}
            def __enter__(self): return self
            def __exit__(self, *args): return False
        spoken = []
        server = chain.ChainServer("/unused")
        server.say = lambda conn, text, *args, **kwargs: spoken.append(text)
        rounds = {"buf": "", "text": "", "said": False, "first_audio": None}
        with mock.patch("urllib.request.urlopen",
                        return_value=FakeResponse(b"".join(events))):
            content, calls = server._stream_round(
                None, {"tool_choice": {"type": "function",
                                       "function": {"name": "web_search"}}},
                rounds, [0], 0.0)
        self.assertIn("Ich suche", content)
        self.assertEqual(calls[0]["function"]["name"], "web_search")
        self.assertEqual(rounds["buf"], "")
        self.assertEqual(spoken, [])

    def test_streaming_tool_round_never_speaks_a_preamble_in_auto_mode(self):
        import io
        from unittest import mock
        events = [
            b'data: {"choices":[{"delta":{"content":"Gerne! Ich schaue."}}]}\n',
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"x",'
            b'"function":{"name":"web_search","arguments":"{}\"}}]}}]}\n',
            b'data: [DONE]\n',
        ]
        class FakeResponse(io.BytesIO):
            headers = {"Content-Type": "text/event-stream"}
            def __enter__(self): return self
            def __exit__(self, *args): return False
        spoken = []
        server = chain.ChainServer("/unused")
        server.say = lambda conn, text, *args, **kwargs: spoken.append(text)
        rounds = {"buf": "", "text": "", "said": False, "first_audio": None}
        with mock.patch("urllib.request.urlopen",
                        return_value=FakeResponse(b"".join(events))):
            content, calls = server._stream_round(
                None, {"tool_choice": "auto"}, rounds, [0], 0.0)
        self.assertIn("Gerne", content)
        self.assertEqual(calls[0]["function"]["name"], "web_search")
        self.assertEqual(rounds["buf"], "")
        self.assertEqual(spoken, [])
