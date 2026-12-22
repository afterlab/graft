"""OmniVoice without weights: the network against transformers' Qwen3 under a given mask, the audio tokenizer's shapes, the masked decoding (schedule,
prompt layout, the unconditioned pass's padding, seeds), the voice attributes, the language table, the text and the audio helpers, and the node on
a tiny random folder of our own. No GPU, no model file, no network.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-tts/tests`."""

from __future__ import annotations

import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import graft as g
import numpy as np
import torch

from graft_tts.omnivoice import audio as oa, languages, loader as ol, net as onet, nodes as ov_nodes, pipeline as op, text as ot
from graft_tts.omnivoice.codec import conv_length
from graft_tts.omnivoice.config import ModelConfig, OmniVoiceError
from graft_tts_dev import omnivoice_tiny

PACK = Path(__file__).resolve().parents[1]
RATE = 24000


def tone(seconds: float, level: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return (level * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * RATE), dtype=np.float32)


class Declaration(unittest.TestCase):
    def test_the_node_the_folder_rule_and_the_download_are_declared(self):
        spec = next(d.spec for d in g.declarations() if d.spec["id"] == "OmniVoiceSpeak")
        self.assertEqual([i["name"] for i in spec["inputs"]][:6], ["model", "text", "language", "voice", "reference", "reference_text"])
        self.assertEqual([o["ty"] for o in spec["outputs"]], ["Audio"])
        rules = [r for table, r in g.decl._PLUGIN_DECLS["model_rules"] if table.startswith("graft_tts.") and r.get("arch") == "omnivoice"]
        self.assertEqual(len(rules), 1)
        self.assertEqual((rules[0]["kind"], rules[0]["config"]), ("tts", {"model_type": "omnivoice"}))
        manifest = json.loads((PACK / "graft-plugin.json").read_text(encoding="utf-8"))
        model = next(m for m in manifest["models"] if m["id"] == "omnivoice")
        self.assertEqual({f["path"] for f in model["files"]}, {"config.json", "model.safetensors", "tokenizer.json", "audio_tokenizer/config.json",
                                                                "audio_tokenizer/model.safetensors", "audio_tokenizer/LICENSE"})
        self.assertTrue(all(len(f["sha256"]) == 64 for f in model["files"]))

    def test_the_download_question_names_both_licences(self):
        manifest = json.loads((PACK / "graft-plugin.json").read_text(encoding="utf-8"))
        lic = next(m for m in manifest["models"] if m["id"] == "omnivoice")["license"]
        self.assertIn("CC-BY-NC", lic["name"])
        self.assertIn("Boson", lic["name"])
        for words in ("non-commercial", "CC-BY-NC", "Higgs Audio 2 Community License", "100,000", "Llama 3"):
            self.assertIn(words, lic["note"])


class Config(unittest.TestCase):
    def test_the_tiny_config_reads_and_another_model_type_is_refused(self):
        cfg = ModelConfig.read(omnivoice_tiny.config())
        self.assertEqual((cfg.codebooks, cfg.mask_id, cfg.audio_vocab, cfg.llm.head_dim, cfg.llm.kv_heads), (8, 1024, 1025, 8, 2))
        other = omnivoice_tiny.config()
        other["model_type"] = "voxcpm"
        with self.assertRaisesRegex(OmniVoiceError, "not omnivoice"):
            ModelConfig.read(other)
        bad = omnivoice_tiny.config()
        bad["llm_config"]["rope_parameters"] = {"rope_type": "yarn", "rope_theta": 1.0}
        with self.assertRaisesRegex(OmniVoiceError, "unsupported rope type"):
            ModelConfig.read(bad)


class Network(unittest.TestCase):
    def test_the_stack_is_transformers_qwen3_under_a_given_mask(self):
        from transformers import AutoConfig, Qwen3Model

        cfg = ModelConfig.read(omnivoice_tiny.config())
        torch.manual_seed(0)
        mine = onet.Stack(cfg.llm).eval()
        for p in mine.parameters():
            p.data.normal_(0, 0.3)
        ref = Qwen3Model(AutoConfig.for_model(**omnivoice_tiny.config()["llm_config"])).eval()
        ref.load_state_dict(mine.state_dict())
        embeds = torch.randn(2, 9, 32)
        mask = torch.ones(2, 1, 9, 9, dtype=torch.bool)
        mask[1, :, 5:, :] = False  # a padded row reads itself only, as the unconditioned pass does
        mask[1, :, 5:, 5:] = torch.eye(4, dtype=torch.bool)
        mask[1, :, :5, 5:] = False
        with torch.no_grad():
            torch.testing.assert_close(mine(embeds, mask), ref(inputs_embeds=embeds, attention_mask=mask).last_hidden_state, atol=1e-5, rtol=1e-5)

    def test_a_position_reads_the_ones_after_it(self):
        cfg = ModelConfig.read(omnivoice_tiny.config())
        torch.manual_seed(1)
        stack = onet.Stack(cfg.llm).eval()
        for p in stack.parameters():
            p.data.normal_(0, 0.3)
        a = torch.randn(1, 6, 32)
        b = a.clone()
        b[:, 5] += 1.0
        mask = torch.ones(1, 1, 6, 6, dtype=torch.bool)
        with torch.no_grad():
            self.assertFalse(torch.allclose(stack(a, mask)[:, 0], stack(b, mask)[:, 0]))


class Tiny(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.folder = omnivoice_tiny.build(Path(cls.dir.name) / "omnivoice")
        cls.bundle = ol.load_bundle(cls.folder, torch.float32)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_the_folder_loads_with_its_audio_tokenizer_in_float32(self):
        self.assertEqual((self.bundle.codec.sample_rate, self.bundle.codec.frame_rate, self.bundle.codec.cfg.num_quantizers), (24000, 25, 8))
        self.assertEqual(next(self.bundle.codec.parameters()).dtype, torch.float32)

    def test_an_incomplete_folder_is_named(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "config.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(OmniVoiceError, "missing: model.safetensors, tokenizer.json, audio_tokenizer/config.json"):
                ol.check_folder(Path(d))

    def test_a_tokenizer_without_the_control_tokens_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            from tokenizers import Tokenizer, models

            Tokenizer(models.WordLevel({"a": 0}, unk_token="a")).save(str(Path(d) / "tokenizer.json"))
            with self.assertRaisesRegex(OmniVoiceError, "control tokens: <"):
                ol.load_tokenizer(Path(d))

    def test_the_audio_tokenizer_gives_a_frame_per_hop_and_decodes_them_to_a_whole_number_of_hops(self):
        codec = self.bundle.codec
        for n in (48000, 47900, 30001):
            x = torch.from_numpy(tone(n / RATE))[None, None]
            codes = codec.encode(x)
            self.assertEqual(tuple(codes.shape[:2]), (1, 8))
            self.assertLess(abs(codes.shape[2] - n / 960), 1.5)
            self.assertEqual(codec.decode(codes).shape, (1, 1, codes.shape[2] * 960))
            self.assertTrue(((codes >= 0) & (codes < 1024)).all())
        self.assertEqual(conv_length(48000, codec._encoder_convs), 50)

    def test_the_prompt_is_style_text_reference_and_masked_target(self):
        b = self.bundle
        ref = op.Reference(torch.randint(0, 1024, (8, 5)), "A line.", 0.05)
        ids, mask = op.prompt_ids(b, "Hi", 7, ref=ref, lang="en", instruct="female")
        tok = b.tokenizer
        style = tok("<|denoise|><|lang_start|>en<|lang_end|><|instruct_start|>female<|instruct_end|>")
        text = tok("<|text_start|>A line. Hi<|text_end|>")
        n = len(style) + len(text)
        self.assertEqual(ids.shape, (1, 8, n + 5 + 7))
        for row in range(8):
            self.assertEqual(ids[0, row, :n].tolist(), style + text)
        torch.testing.assert_close(ids[0, :, n:n + 5], ref.codes)
        self.assertTrue((ids[0, :, n + 5:] == 1024).all())
        self.assertEqual(mask.tolist(), [False] * n + [True] * 12)
        # no reference: no denoise token, "None" for what is not given, and only the target is audio
        ids, mask = op.prompt_ids(b, "Hi", 4, ref=None, lang=None, instruct=None)
        style = tok("<|lang_start|>None<|lang_end|><|instruct_start|>None<|instruct_end|>")
        self.assertEqual(ids[0, 0, :len(style)].tolist(), style)
        self.assertEqual(int(mask.sum()), 4)

    def test_the_schedule_fills_every_position_with_the_authors_shifted_steps(self):
        self.assertEqual(op.unmask_schedule(10, 8, 4), [3, 5, 12, 60])
        for steps, length in ((1, 5), (7, 33), (32, 125)):
            plan = op.unmask_schedule(length, 8, steps)
            self.assertEqual((len(plan), sum(plan)), (steps, length * 8))
            self.assertGreaterEqual(min(plan), 0)

    def test_the_unconditioned_row_reads_the_same_with_and_without_its_padding(self):
        b = self.bundle
        seen = []
        real = b.net.hidden

        def spy(ids, amask, attn):
            out = real(ids, amask, attn)
            seen.append((ids.clone(), amask.clone(), attn.clone(), out))
            return out

        with mock.patch.object(b.net, "hidden", spy):
            op.generate_tokens(b, "Hello there.", 6, ref=None, lang=None, instruct=None, steps=1, guidance=2.0, generator=torch.Generator().manual_seed(0))
        ids, amask, attn, out = seen[0]
        self.assertEqual(ids.shape[0], 2)
        self.assertGreater(ids.shape[2], 6)
        alone = real(ids[1:2, :, :6], amask[1:2, :6], torch.ones(1, 1, 6, 6, dtype=torch.bool))
        torch.testing.assert_close(out[1:2, :6], alone, atol=1e-5, rtol=1e-5)

    def test_decoding_is_seeded_and_leaves_no_mask(self):
        b = self.bundle

        def run(seed, **kw):
            return op.generate_tokens(b, "Hello.", 9, ref=None, lang=None, instruct=None, steps=3, guidance=2.0,
                                      generator=torch.Generator().manual_seed(seed), **kw)

        a = run(1)
        self.assertEqual(a.shape, (8, 9))
        self.assertTrue(((a >= 0) & (a < 1024)).all())
        torch.testing.assert_close(a, run(1))
        self.assertFalse(torch.equal(a, run(2)))
        calls = []
        run(1, on_step=lambda: calls.append(1))
        self.assertEqual(len(calls), 3)

    def test_without_guidance_there_is_one_pass_and_the_text_still_matters(self):
        b = self.bundle
        widths, first = [], []
        real = b.net.hidden

        def spy(ids, m, a):
            out = real(ids, m, a)
            widths.append(ids.shape[0])
            first.append(out)
            return out

        with mock.patch.object(b.net, "hidden", spy):
            for text in ("Hello.", "Goodbye now."):
                op.generate_tokens(b, text, 9, ref=None, lang=None, instruct=None, steps=1, guidance=0.0, generator=torch.Generator().manual_seed(1))
        self.assertEqual(set(widths), {1})
        self.assertNotEqual(first[0].shape, first[1].shape)  # the text is part of what the one pass reads

    def test_cancel_is_asked_before_every_step(self):
        asked = []
        op.speak(self.bundle, "Hi there.", steps=3, seed=0, cancel=lambda: asked.append(1))
        self.assertEqual(len(asked), 3)

        def stop():
            raise RuntimeError("stopped")

        with self.assertRaisesRegex(RuntimeError, "stopped"):
            op.speak(self.bundle, "Hi there.", steps=3, seed=0, cancel=stop)

    def test_speech_is_24_khz_with_faded_and_padded_ends(self):
        wave = op.speak(self.bundle, "Hi there.", steps=3, seed=0)
        self.assertEqual((wave.dtype, wave.ndim), (np.float32, 1))
        self.assertTrue(np.isfinite(wave).all())
        pad = int(0.1 * RATE)
        self.assertTrue((wave[:pad] == 0).all() and (wave[-pad:] == 0).all())
        self.assertTrue(0.3 < float(np.abs(wave).max()) <= 0.5 + 1e-3)  # no reference: the peak is brought to 0.5 (before the fade)

    def test_a_reference_keeps_the_level_of_a_quiet_clip_and_needs_its_transcript(self):
        clip = torch.from_numpy(tone(2.0, 0.02))
        wave = op.speak(self.bundle, "Hi there.", reference=clip, reference_text="A line", steps=3, seed=0)
        self.assertGreater(wave.shape[0], 0)
        self.assertLessEqual(float(np.abs(wave).max()), 0.2 + 1e-3)  # the clip's rms (0.014) is under 0.1: the output is scaled down with it
        with self.assertRaisesRegex(OmniVoiceError, "needs its transcript"):
            op.speak(self.bundle, "Hi there.", reference=clip, reference_text=" ", steps=1)
        with self.assertRaisesRegex(OmniVoiceError, "connect the clip"):
            op.speak(self.bundle, "Hi there.", reference_text="words", steps=1)
        with self.assertRaisesRegex(OmniVoiceError, "less than half a second"):
            op.speak(self.bundle, "Hi there.", reference=torch.from_numpy(tone(0.2)), reference_text="x", steps=1)

    def test_a_reference_is_prepared_as_the_authors_do(self):
        quiet = torch.from_numpy(np.concatenate([silence(1.0), tone(2.0, 0.02), silence(1.0)]))
        ref = op.prepare_reference(self.bundle, quiet, "What it says")
        self.assertEqual(ref.text, "What it says.")
        self.assertLess(ref.rms, 0.1)
        self.assertAlmostEqual(ref.codes.shape[1] / 25, 2.0 + 0.3, delta=0.2)  # the tone, a tenth of a second before and two after it
        self.assertEqual(ref.codes.shape[0], 8)

    def test_long_text_is_spoken_in_pieces_and_the_later_pieces_take_the_first_as_their_reference(self):
        calls = []
        real = op.generate_tokens

        def spy(b, text, length, **kw):
            calls.append((text, kw["ref"]))
            return real(b, text, length, **kw)

        text = " ".join(f"This is sentence number {n} of a longer text." for n in range(12))
        with mock.patch.object(op, "CHUNK_THRESHOLD_SECONDS", 2.0), mock.patch.object(op, "CHUNK_SECONDS", 2.0), mock.patch.object(op, "generate_tokens", spy):
            wave = op.speak(self.bundle, text, steps=1, seed=0)
        self.assertGreater(len(calls), 2)
        self.assertIsNone(calls[0][1])
        for chunk, ref in calls[1:]:
            self.assertEqual(ref.text, calls[0][0])
        self.assertEqual(" ".join(c for c, _ in calls), text)
        self.assertGreater(wave.shape[0], 0)


class Languages(unittest.TestCase):
    def test_names_and_ids_resolve_and_the_rest_is_a_sentence(self):
        self.assertEqual([languages.resolve_language(x) for x in ("German", "german", "de", "DE", " en ")], ["de", "de", "de", "de", "en"])
        self.assertEqual([languages.resolve_language(x) for x in ("", None, "None", "none")], [None] * 4)
        with self.assertRaisesRegex(OmniVoiceError, "does not know the language 'Klingon'"):
            languages.resolve_language("Klingon")
        with self.assertRaisesRegex(OmniVoiceError, r"'Arabic'.*Names that are close: .*Arabic \(a"):  # no plain Arabic in the table
            languages.resolve_language("Arabic")
        with self.assertRaisesRegex(OmniVoiceError, r"Names that are close: .*German \(de\)"):
            languages.resolve_language("Germann")
        self.assertEqual(languages.resolve_language("Standard Arabic"), "arb")

    def test_more_than_600_languages_with_a_name_each(self):
        self.assertGreater(len(languages.LANGUAGES), 600)
        self.assertEqual(len(set(languages.BY_NAME.values())), len(languages.BY_NAME))
        self.assertEqual(languages.LANGUAGES["id"], "Indonesian")


class VoiceAttributes(unittest.TestCase):
    def test_attributes_are_checked_and_written_in_one_language(self):
        self.assertEqual(ot.resolve_instruct("Female, Young Adult"), "female, young adult")
        self.assertEqual(ot.resolve_instruct("female, young adult", use_zh=True), "女，青年")
        self.assertEqual(ot.resolve_instruct("male，elderly"), "male, elderly")
        self.assertEqual(ot.resolve_instruct("male, 四川话"), "男，四川话")
        self.assertEqual(ot.resolve_instruct("female, british accent", use_zh=True), "female, british accent")
        self.assertIsNone(ot.resolve_instruct("  "))
        self.assertIsNone(ot.resolve_instruct(None))

    def test_a_misspelling_a_clash_and_a_mix_are_refused_with_a_sentence(self):
        with self.assertRaisesRegex(OmniVoiceError, "'femal' \\(did you mean 'female'"):
            ot.resolve_instruct("femal")
        with self.assertRaisesRegex(OmniVoiceError, "at most one of each kind.*'male' and 'female'"):
            ot.resolve_instruct("male, female")
        with self.assertRaisesRegex(OmniVoiceError, "dialect and an English accent"):
            ot.resolve_instruct("british accent, 四川话")
        with self.assertRaisesRegex(OmniVoiceError, "not supported: 'very loud'"):
            ot.resolve_instruct("very loud")


class Text(unittest.TestCase):
    def test_chunks_split_at_sentences_not_after_abbreviations_and_short_ones_join_a_neighbour(self):
        text = "Mr. Smith went home. He slept. Then he woke up."
        self.assertEqual(ot.chunk_text(text, 30), ["Mr. Smith went home. He slept.", "Then he woke up."])
        self.assertEqual(ot.chunk_text(text, 12), ["Mr. Smith went home.", "He slept.", "Then he woke up."])
        self.assertEqual(ot.chunk_text("Hi. A long second sentence here.", 20, min_chunk_len=5), ["Hi. A long second sentence here."])
        self.assertEqual(ot.chunk_text("你好。今天很好。", 5), ["你好。", "今天很好。"])
        self.assertEqual(ot.chunk_text("", 5), [])

    def test_a_transcript_gets_a_full_stop_and_the_prompt_text_is_tidied(self):
        self.assertEqual([ot.add_punctuation(x) for x in ("Hello", "Hi!", "你好", " ", "Wait...")], ["Hello.", "Hi!", "你好。", "", "Wait..."])
        self.assertEqual(ot.combine_text("Hello  world\n", "Ref text"), "Ref text Hello world")
        self.assertEqual(ot.combine_text("你好 世界"), "你好世界")
        self.assertEqual(ot.combine_text("（a）"), "(a)")

    def test_every_non_verbal_mark_is_encoded_on_its_own(self):
        pieces = []

        def encode(s):
            pieces.append(s)
            return [len(s)]

        self.assertEqual(ot.tokenize_with_marks("ab [laughter] cd[sigh]", encode), [3, 10, 3, 6])
        self.assertEqual(pieces, ["ab ", "[laughter]", " cd", "[sigh]"])
        self.assertEqual(ot.tokenize_with_marks("a [B EY1 S] b", encode)[-1], len("a [B EY1 S] b"))  # a pronunciation hint is plain text

    def test_the_duration_estimate_follows_the_reference_and_the_script(self):
        self.assertAlmostEqual(ot.estimate_duration("hello", "hello", 100), 100.0)
        self.assertAlmostEqual(ot.estimate_duration("hello", "hello", 10), 50 * (10 / 50) ** (1 / 3))  # short estimates are raised
        self.assertEqual(ot.estimate_duration("hello", "", 10), 0.0)
        self.assertEqual(ot.total_weight("你好"), 6.0)
        self.assertEqual(ot.total_weight("ab 1"), 1 + 1 + 0.2 + 3.5)
        self.assertEqual(ot.total_weight("e\u0301"), 1.0)  # a combining mark is silent


class Audio(unittest.TestCase):
    def test_a_long_silence_in_the_middle_is_cut_to_what_is_kept_at_each_side(self):
        x = np.concatenate([tone(1.0), silence(2.0), tone(1.0)])
        out = oa.remove_silence(x, RATE, mid_sil=500, lead_sil=100, trail_sil=100)
        self.assertAlmostEqual(out.shape[0] / RATE, 3.0, delta=0.03)  # 1 s of tone, 0.5 s of silence kept on each side, 1 s of tone
        short = np.concatenate([tone(1.0), silence(0.3), tone(1.0)])
        self.assertAlmostEqual(oa.remove_silence(short, RATE, mid_sil=500).shape[0] / RATE, 2.3, delta=0.03)

    def test_the_ends_keep_only_the_asked_silence(self):
        x = np.concatenate([silence(1.0), tone(1.0), silence(1.0)])
        out = oa.remove_silence(x, RATE, mid_sil=0, lead_sil=100, trail_sil=200)
        self.assertAlmostEqual(out.shape[0] / RATE, 1.3, delta=0.03)
        self.assertEqual(oa.remove_silence(silence(2.0), RATE, mid_sil=500).shape[0], 0)

    def test_the_result_is_on_the_16_bit_grid_like_the_authors(self):
        out = oa.remove_silence(tone(1.0, 0.3) + 1e-5, RATE, mid_sil=500)
        np.testing.assert_allclose(out * 32768, np.round(out * 32768), atol=1e-3)
        self.assertEqual(out.dtype, np.float32)

    def test_fades_pad_and_the_join_of_pieces(self):
        x = np.ones(RATE, dtype=np.float32)
        out = oa.fade_and_pad(x, RATE, pad=0.1, fade=0.1)
        self.assertEqual(out.shape[0], RATE + 2 * 2400)
        self.assertEqual((out[:2400].max(), out[2400], out[2400 + 2399 + 1000]), (0.0, 0.0, 1.0))
        self.assertAlmostEqual(float(out[-2401]), 0.0, places=3)
        self.assertEqual(oa.fade_and_pad(np.zeros(0, np.float32), RATE).shape[0], 0)
        tiny = oa.fade_and_pad(np.ones(100, dtype=np.float32), RATE, pad=0, fade=1.0)  # the fade is at most half the clip
        self.assertEqual((tiny[0], tiny[48] < 1.0, tiny[-1]), (0.0, True, 0.0))
        joined = oa.cross_fade([x, x], RATE, gap=0.3)
        self.assertEqual(joined.shape[0], 2 * RATE + 2400)  # a third of the gap of silence between the pieces
        self.assertEqual(oa.cross_fade([x], RATE).shape[0], RATE)

    def test_finish_scales_to_the_reference_or_to_a_peak_of_half(self):
        x = tone(1.0, 0.8)
        loud = op.finish(x, RATE, None)
        self.assertAlmostEqual(float(np.abs(loud).max()), 0.5, places=2)
        quiet = op.finish(x, RATE, 0.05)
        self.assertAlmostEqual(float(np.abs(quiet).max()) / float(np.abs(oa.remove_silence(x, RATE, 500, 100, 100)).max()), 0.5, places=2)
        full = op.finish(x, RATE, 0.3)  # a reference at or over 0.1 leaves the level alone
        self.assertAlmostEqual(float(np.abs(full).max()), 0.8, places=2)
        with self.assertRaisesRegex(OmniVoiceError, "no speech"):
            op.finish(silence(1.0), RATE, None)


class FakeModels:
    def get(self, key, *, arch, label, load, residency):
        self.arch, self.key = arch, key
        return SimpleNamespace(module=load())

    @contextlib.contextmanager
    def use(self, entry, device):
        yield entry


class Node(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.folder = omnivoice_tiny.build(Path(cls.dir.name) / "omnivoice")

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def run_node(self, **kw):
        models = FakeModels()
        ctx = SimpleNamespace(device=None, models=models, progress=lambda *a: None, check_cancelled=lambda: None, log=SimpleNamespace(info=lambda *a: None))
        args = dict(model=SimpleNamespace(path=str(self.folder), sha256="", name="tiny"), text="Hi there.", language="", voice="", reference=None,
                    reference_text="", steps=2, guidance=2.0, speed=1.0, seed=0)
        out = ov_nodes.omnivoice_speak(ctx, **(args | kw))
        self.assertEqual(models.arch, "omnivoice")
        return out

    def test_the_node_returns_24_khz_mono_audio(self):
        out = self.run_node()["audio"]
        self.assertEqual((out.sample_rate, tuple(out.waveform.shape[:2]), out.waveform.dtype), (24000, (1, 1), torch.float32))

    def test_language_voice_and_speed_reach_the_pipeline(self):
        seen = {}
        real = op.speak

        def spy(b, text, **kw):
            seen.update(kw)
            return real(b, text, **kw)

        with mock.patch.object(op, "speak", spy):
            self.run_node(language="German", voice="female, elderly", speed=1.5, steps=3, seed=5)
        self.assertEqual((seen["language"], seen["voice"], seen["speed"], seen["steps"], seen["seed"]), ("German", "female, elderly", 1.5, 3, 5))
        slow = self.run_node(speed=0.5)["audio"].waveform.shape[-1]
        fast = self.run_node(speed=2.0)["audio"].waveform.shape[-1]
        self.assertGreater(slow, fast)

    def test_a_reference_of_any_rate_and_layout_is_cloned(self):
        clip = g.AudioValue(torch.randn(1, 2, 22050) * 0.1, 22050)
        out = self.run_node(reference=clip, reference_text="A clip.")["audio"]
        self.assertGreater(out.waveform.shape[-1], 0)

    def test_what_the_user_can_get_wrong_is_a_sentence(self):
        with self.assertRaisesRegex(g.UserError, "no text"):
            self.run_node(text="  ")
        with self.assertRaisesRegex(g.UserError, "connect the clip"):
            self.run_node(reference_text="words")
        with self.assertRaisesRegex(g.UserError, "does not know the language"):
            self.run_node(language="Klingon")
        with self.assertRaisesRegex(g.UserError, "not supported: 'loud'"):
            self.run_node(voice="loud")
        with self.assertRaisesRegex(g.UserError, "not a complete OmniVoice folder"):
            self.run_node(model=SimpleNamespace(path=str(Path(self.dir.name) / "none"), sha256="", name="none"))


if __name__ == "__main__":
    unittest.main()
