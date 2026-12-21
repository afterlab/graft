"""Cohere Transcribe 2.0 without weights: the CTC functions that stand in for torchaudio, and the pipeline and both nodes on a tiny random model
of our own (real processor classes, a character tokenizer; it speaks letters, not words). No GPU, no model file, no network.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-tts/tests`."""

from __future__ import annotations

import contextlib
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import graft as g
import numpy as np
import torch

from graft_tts.cohere import ctc, nodes as cohere_nodes, pipeline as cp
from graft_tts_dev import cohere_tiny

RATE = cp.RATE


def noise(seconds: float, seed: int = 0) -> np.ndarray:
    return (np.random.default_rng(seed).standard_normal(int(seconds * RATE)) * 0.1).astype(np.float32)


def collapse(path: tuple[int, ...], blank: int) -> list[int]:
    return [k for i, k in enumerate(path) if k != blank and (i == 0 or path[i - 1] != k)]


class Declaration(unittest.TestCase):
    def test_the_nodes_and_the_stt_folder_rule_are_declared(self):
        specs = {d.spec["id"]: d.spec for d in g.declarations() if d.spec["id"].startswith("Cohere")}
        self.assertEqual(set(specs), {"CohereTranscribe", "CohereAlignText"})
        self.assertEqual([o["name"] for o in specs["CohereTranscribe"]["outputs"]], ["text", "cues", "segments", "starts", "ends"])
        self.assertEqual([o["name"] for o in specs["CohereAlignText"]["outputs"]], ["cues", "segments", "starts", "ends", "unaligned"])
        rules = [r for table, r in g.decl._PLUGIN_DECLS["model_rules"] if table.startswith("graft_tts.") and r.get("arch") == "cohere_stt"]
        self.assertEqual(len(rules), 1)
        self.assertEqual((rules[0]["kind"], rules[0]["config"]), ("stt", {"model_type": "cohere_asr_v2"}))
        self.assertIn("alignment_tokenizer/tokenizer.json", rules[0]["files"])


class Ctc(unittest.TestCase):
    def test_the_alignment_is_the_best_labelling_of_every_one_checked(self):
        torch.manual_seed(0)
        for targets, frames in (([1, 2], 6), ([1, 1], 5), ([2, 1, 2], 7)):
            log_probs = torch.randn(1, frames, 3).log_softmax(-1)
            labels, scores = ctc.forced_align(log_probs, torch.tensor([targets]), blank=0)
            best = max((sum(float(log_probs[0, t, k]) for t, k in enumerate(p)), p)
                       for p in itertools.product(range(3), repeat=frames) if collapse(p, 0) == targets)
            self.assertEqual(labels.shape, (1, frames))
            self.assertAlmostEqual(float(scores.sum()), best[0], places=4)
            self.assertEqual(collapse(tuple(labels[0].tolist()), 0), targets)

    def test_too_few_frames_for_the_targets_and_their_repeats_are_refused(self):
        with self.assertRaisesRegex(ValueError, "too few"):
            ctc.forced_align(torch.zeros(1, 2, 3), torch.tensor([[1, 1]]), blank=0)

    def test_runs_of_one_label_are_merged_and_blanks_dropped(self):
        spans = ctc.merge_tokens(torch.tensor([0, 1, 1, 0, 1, 2, 2, 2, 0]), torch.tensor([0.0, 1.0, 3.0, 0.0, 5.0, 2.0, 2.0, 2.0, 0.0]), blank=0)
        self.assertEqual([(s.token, s.start, s.end) for s in spans], [(1, 1, 3), (1, 4, 5), (2, 5, 8)])
        self.assertAlmostEqual(spans[0].score, 2.0)

    def test_it_agrees_with_torchaudio_where_that_is_installed(self):
        try:
            import torchaudio.functional as taf
        except ImportError:
            self.skipTest("torchaudio is not installed (Graft does not ship it)")
        torch.manual_seed(1)
        log_probs = torch.randn(1, 30, 6).log_softmax(-1)
        targets = torch.tensor([[1, 2, 2, 3, 4, 4, 5]])
        mine, _ = ctc.forced_align(log_probs, targets, blank=0)
        theirs, _ = taf.forced_align(log_probs, targets, blank=0)
        self.assertEqual(mine.tolist(), theirs.tolist())


class Tiny(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.folder = cohere_tiny.build(Path(cls.dir.name))
        cls.model = cp.load_model(cls.folder, torch.float32)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def run_transcribe(self, wave, **kw):
        args = dict(device=torch.device("cpu"), dtype=torch.float32, language="en", mode="verbatim", timestamps="word", max_chars=84, beams=1, batch_size=2,
                    progress=lambda i, n: None, cancel=lambda: None)
        return cp.transcribe(self.model, wave, **(args | kw))

    def test_the_folder_loads_with_its_processor_and_alignment_tokenizer(self):
        from transformers import CohereAsrV2ForConditionalGeneration

        self.assertIsInstance(self.model, CohereAsrV2ForConditionalGeneration)
        self.assertEqual(type(self.model.graft_processor).__name__, "CohereAsrV2Processor")
        self.assertGreater(len(self.model.graft_processor.alignment_tokenizer), 20)

    def test_a_streamed_model_says_it_computes_on_the_card(self):
        from graft.memory import mark_streamed

        model = cp.model_class()(self.model.config).eval()
        self.assertEqual(model.device, torch.device("cpu"))
        mark_streamed(model, torch.device("cuda", 0))
        try:
            self.assertEqual(model.device, torch.device("cuda", 0))  # generate puts its start and stop tokens there
        finally:
            mark_streamed(model, None)

    def test_without_timestamps_each_piece_of_audio_is_one_cue_covering_the_audio(self):
        cues = self.run_transcribe(noise(40), timestamps="none")
        self.assertEqual(len(cues), 2)
        self.assertEqual((cues[0]["start"], cues[-1]["end"]), (0.0, 40.0))
        self.assertEqual(cues[0]["end"], cues[1]["start"])
        self.assertTrue(all(c["text"] and "words" not in c for c in cues))

    def test_word_times_are_in_order_inside_their_piece_and_greedy_and_beam_search_both_give_them(self):
        for beams in (1, 2):
            cues = self.run_transcribe(noise(40), beams=beams)
            words = [w for c in cues for w in c["words"]]
            self.assertGreaterEqual(len(words), 2)
            self.assertTrue(all(0.0 <= w["start"] < w["end"] <= 40.0 for w in words), words)
            self.assertTrue(all(b["start"] >= a["end"] - 1e-6 for a, b in zip(words, words[1:])), words)
            self.assertEqual(cues[0]["text"], " ".join(w["text"] for w in cues[0]["words"]))
            self.assertGreater(cues[1]["start"], 14.0)  # the second piece's times carry its offset

    def test_progress_moves_per_group_and_a_cancel_stops_before_the_next(self):
        seen = []
        self.run_transcribe(noise(70), batch_size=1, progress=lambda i, n: seen.append((i, n)))
        pieces = seen[0][1]
        self.assertGreaterEqual(pieces, 3)
        self.assertEqual(seen, [(i, pieces) for i in range(pieces)] + [(pieces, pieces)])

        class Stop(Exception):
            pass

        calls = []

        def cancel():
            calls.append(1)
            if len(calls) == 2:
                raise Stop

        with self.assertRaises(Stop):
            self.run_transcribe(noise(70), batch_size=1, cancel=cancel)
        self.assertEqual(len(calls), 2)

    def test_audio_under_four_seconds_needs_a_language_and_an_unknown_language_is_refused(self):
        with self.assertRaisesRegex(ValueError, "set the language"):
            self.run_transcribe(noise(3), language="auto")
        self.assertTrue(self.run_transcribe(noise(3), language="en", timestamps="none"))
        with self.assertRaisesRegex(ValueError, "not one of Cohere"):
            self.run_transcribe(noise(5), language="xx")

    def test_text_written_without_spaces_is_joined_without_them(self):
        cues = [{"text": "今日 は", "words": [{"text": "今日"}, {"text": "は"}]}, {"text": "晴れ", "words": [{"text": "晴れ"}]}]
        self.assertEqual(cp.cue_text(cues, "ja"), "今日 は晴れ")
        self.assertEqual(cp.cue_text(cues, None), "今日 は晴れ")
        self.assertEqual(cp.cue_text([{"text": "one"}, {"text": "two"}], None), "one two")
        self.assertTrue(cp.unspaced("zh", "x"))
        self.assertFalse(cp.unspaced("en", "今日"))
        cues = self.run_transcribe(noise(5), language="ja")
        self.assertTrue(all(c["text"] == "".join(w["text"] for w in c["words"]) for c in cues))

    def test_words_the_processor_cannot_time_stay_in_the_text_glued_to_a_neighbour(self):
        def fake(words, pieces=None):
            tokenizer = SimpleNamespace(tokenize=lambda text: pieces,
                                        convert_tokens_to_string=lambda parts: b"".join(p.encode("latin-1") if max(map(ord, p)) < 256 else p.encode("utf-8")
                                                                                       for p in parts).decode("utf-8", errors="replace"))
            return SimpleNamespace(_map_to_ctc_labels=lambda text, no_space: words, tokenizer=tokenizer)

        chunks = [{"text": "a", "timestamp": (0.0, 0.5)}, {"text": "b", "timestamp": (0.5, 1.0)}]
        words = cp.words_of(fake([("a", [1]), (",", []), ("b", [2]), (".", [])]), "a , b .", "en", chunks, 10.0)
        self.assertEqual([(w["text"], w["start"], w["end"]) for w in words], [("a ,", 10.0, 10.5), ("b .", 10.5, 11.0)])
        # a word the audio did not reach is no part of it; one without labels at the start goes to the first word
        words = cp.words_of(fake([("-", []), ("a", [1]), ("b", [2]), ("c", [3])]), "- a b c", "en", chunks, 0.0)
        self.assertEqual([w["text"] for w in words], ["- a", "b"])
        # a Japanese character of three byte tokens split between two timed tokens stays whole
        char = "あ".encode("utf-8").decode("latin-1")
        pieces = ["、", char[0], char[1:], "い"]
        chunks = [{"text": "x", "timestamp": (1.0, 1.1)}, {"text": "y", "timestamp": (1.1, 1.2)}, {"text": "z", "timestamp": (1.2, 1.3)}]
        words = cp.words_of(fake([("x", [1]), ("y", [2]), ("z", [3]), ("w", [])], pieces), "text", "ja", chunks, 0.0)
        self.assertEqual([(w["text"], w["start"], w["end"]) for w in words], [("、", 1.0, 1.1), ("あい", 1.1, 1.3)])

    def test_the_prompt_carries_language_and_mode(self):
        processor = self.model.graft_processor
        for language, mode, tokens in (("en", "clean", ["<|clean|>", "<|en|>"]), (None, "verbatim", ["<|verbatim|>", "<|unklang|>"])):
            ids = processor.apply_transcription_request([noise(1)], language=language, transcript_mode=mode)["decoder_input_ids"][0].tolist()
            self.assertEqual(processor.tokenizer.convert_ids_to_tokens(ids)[-2:], tokens)

    def test_a_known_text_is_timed_across_the_chunks_of_long_audio(self):
        wave = noise(80)  # three chunks of the processor's 35 s with overlap
        for batch in (1, 8):
            cues, unaligned, error = cp.align_text(self.model, wave, "abc def ghi jkl mno.", device=torch.device("cpu"), dtype=torch.float32, language="en",
                                                   max_chars=84, batch_size=batch, progress=lambda i, n: None, cancel=lambda: None)
            words = [w for c in cues for w in c["words"]]
            self.assertEqual([w["text"] for w in words], ["abc", "def", "ghi", "jkl", "mno."])
            self.assertEqual((unaligned, error), ([], None))
            self.assertTrue(all(0.0 <= w["start"] < w["end"] <= 80.0 for w in words))
            self.assertTrue(all(b["start"] >= a["end"] - 1e-6 for a, b in zip(words, words[1:])))

    def test_words_the_audio_cannot_hold_are_listed_as_unaligned(self):
        text = " ".join(["abcdefgh"] * 30)
        cues, unaligned, error = cp.align_text(self.model, noise(2), text, device=torch.device("cpu"), dtype=torch.float32, language="en", max_chars=84,
                                               batch_size=1, progress=lambda i, n: None, cancel=lambda: None)
        self.assertEqual(cues, [])
        self.assertEqual(unaligned, ["abcdefgh"] * 30)
        self.assertIn("frames", error)


class FakeModels:
    def get(self, key, *, arch, label, load, residency):
        self.arch = arch
        return SimpleNamespace(module=load())

    @contextlib.contextmanager
    def use(self, entry, device):
        yield entry


class Nodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.folder = cohere_tiny.build(Path(cls.dir.name))

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def ctx(self):
        return SimpleNamespace(device=None, models=FakeModels(), progress=lambda *a: None, check_cancelled=lambda: None, log=SimpleNamespace(
            info=lambda *a: None, warning=lambda *a: None))

    def model(self):
        return SimpleNamespace(path=str(self.folder), sha256="", name="tiny")

    def audio(self, seconds):
        return g.AudioValue(torch.from_numpy(noise(seconds))[None, None], RATE)

    def test_speech_to_text_gives_the_whisper_nodes_outputs(self):
        out = cohere_nodes.cohere_transcribe(self.ctx(), model=self.model(), audio=self.audio(30), language="en", mode="clean", timestamps="word",
                                             max_chars=84, beams=1, batch_size=4)
        cues = json.loads(out["cues"])
        self.assertEqual(out["segments"], [c["text"] for c in cues])
        self.assertEqual(out["starts"], [c["start"] for c in cues])
        self.assertEqual(out["ends"], [c["end"] for c in cues])
        self.assertEqual(out["text"], " ".join(c["text"] for c in cues))

    def test_align_text_lists_what_it_could_not_time(self):
        out = cohere_nodes.cohere_align_text(self.ctx(), model=self.model(), audio=self.audio(20), text="abc def", language="en", max_chars=84, batch_size=2)
        self.assertEqual(out["unaligned"], [])
        self.assertEqual(json.loads(out["cues"])[0]["text"], "abc def")
        out = cohere_nodes.cohere_align_text(self.ctx(), model=self.model(), audio=self.audio(2), text=" ".join(["abcdefgh"] * 30), language="en",
                                             max_chars=84, batch_size=2)
        self.assertEqual(len(out["unaligned"]), 30)

    def test_what_the_user_can_get_wrong_is_a_sentence(self):
        with self.assertRaisesRegex(g.UserError, "one audio clip"):
            cohere_nodes.cohere_transcribe(self.ctx(), model=self.model(), audio=g.AudioValue(torch.zeros(2, 1, 100), 16000), language="en", mode="clean",
                                           timestamps="word", max_chars=84, beams=1, batch_size=1)
        with self.assertRaisesRegex(g.UserError, "set the language"):
            cohere_nodes.cohere_transcribe(self.ctx(), model=self.model(), audio=self.audio(2), language="auto", mode="clean", timestamps="none",
                                           max_chars=84, beams=1, batch_size=1)
        with self.assertRaisesRegex(g.UserError, "needs the text"):
            cohere_nodes.cohere_align_text(self.ctx(), model=self.model(), audio=self.audio(5), text="  ", language="en", max_chars=84, batch_size=1)


if __name__ == "__main__":
    unittest.main()
