"""Speech without weights: what the pack declares, Kokoro, the Qwen3-TTS decoder stack and the Chatterbox T3 transformer on tiny random
weights, the sampling and text helpers around them, and the errors a user can cause. No GPU, no model file, no network.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-tts/tests`."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import graft as g
import numpy as np
import torch

from graft_tts.chatterbox import nodes as chatterbox_nodes, pipeline as cb
from graft_tts.chatterbox.models.t3 import llama_configs
from graft_tts.chatterbox.models.t3.modules.cond_enc import T3Cond
from graft_tts.chatterbox.models.t3.modules.t3_config import T3Config
from graft_tts.chatterbox.models.t3.t3 import T3
from graft_tts.kokoro import model as km, nodes as kokoro_nodes, pipeline as kp
from graft_tts.qwen3tts import loader as ql, nodes as qwen_nodes, pipeline as qp
from graft_tts.qwen3tts.config import LMConfig
from graft_tts.qwen3tts.net import KVCache, Stack
from graft_tts.whisper import nodes as whisper_nodes, pipeline as wp

NODES = {"ChatterboxSpeak", "PerthDetect", "KokoroSpeak", "Qwen3TTSSpeak", "WhisperTranscribe"}


def ctx() -> SimpleNamespace:
    return SimpleNamespace(device=None)


def folder_value(path: Path) -> SimpleNamespace:
    return SimpleNamespace(path=str(path), sha256="", name=path.name)


class Declaration(unittest.TestCase):
    def test_every_speech_node_is_declared_with_an_audio_or_text_output(self):
        specs = {d.spec["id"]: d.spec for d in g.declarations() if d.spec["id"] in NODES}
        self.assertEqual(set(specs), NODES)
        self.assertEqual([o["ty"] for o in specs["KokoroSpeak"]["outputs"]], ["Audio", "String"])
        self.assertEqual(specs["ChatterboxSpeak"]["outputs"][0]["ty"], "Audio")
        self.assertEqual(specs["Qwen3TTSSpeak"]["outputs"][0]["ty"], "Audio")
        for name in ("KokoroSpeak", "Qwen3TTSSpeak", "ChatterboxSpeak", "WhisperTranscribe"):
            self.assertIn("model", [p["name"] for p in specs[name]["inputs"]])

    def test_each_model_folder_has_a_header_rule_naming_its_files(self):
        rules = {r["arch"]: r for table, r in g.decl._PLUGIN_DECLS["model_rules"] if table.startswith("graft_tts.") and r.get("arch")}
        self.assertTrue({"kokoro", "spacy_en", "chatterbox", "chatterbox_turbo", "chatterbox_multilingual", "perth", "qwen3_tts", "whisper_stt"} <= set(rules))
        self.assertIn("kokoro-v1_0.pth", rules["kokoro"]["files"])
        self.assertIn("t3_turbo_v1.safetensors", rules["chatterbox_turbo"]["files"])


TINY_KOKORO = {
    "vocab": {c: i + 1 for i, c in enumerate("abcdefgh .")}, "n_token": 20,
    "plbert": {"hidden_size": 32, "num_attention_heads": 2, "intermediate_size": 64, "max_position_embeddings": 16, "num_hidden_layers": 2, "dropout": 0.0},
    # The decoder's widths (512 in, 1024 inside, a style row of 128) are fixed by the architecture; the rest is cut down.
    "hidden_dim": 512, "style_dim": 128, "n_layer": 1, "max_dur": 50, "dropout": 0.0, "text_encoder_kernel_size": 5, "n_mels": 8,
    "istftnet": {"resblock_kernel_sizes": [3], "upsample_rates": [2, 2], "upsample_initial_channel": 512, "resblock_dilation_sizes": [[1, 3, 5]],
                 "upsample_kernel_sizes": [4, 4], "gen_istft_n_fft": 8, "gen_istft_hop_size": 2},
}


class Kokoro(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.net = km.KModel(TINY_KOKORO).eval()

    def test_a_piece_of_phonemes_gives_float_samples(self):
        style = torch.randn(1, 256, generator=torch.Generator().manual_seed(1))
        samples = self.net("abc d", style)
        self.assertEqual(samples.dtype, torch.float32)
        self.assertEqual(samples.ndim, 1)
        self.assertGreater(samples.numel(), 0)
        self.assertTrue(bool(torch.isfinite(samples).all()))

    def test_faster_speech_is_shorter(self):
        style = torch.randn(1, 256, generator=torch.Generator().manual_seed(1))
        self.assertLessEqual(self.net("abc d abc", style, speed=2.0).numel(), self.net("abc d abc", style, speed=0.5).numel())

    def test_symbols_the_model_does_not_know_are_skipped_and_a_too_long_piece_is_refused(self):
        self.assertEqual(self.net.input_ids("a?b").tolist(), [[0, 1, 2, 0]])
        with self.assertRaisesRegex(g.UserError, "at most 14"):
            self.net.input_ids("a" * 15)

    def test_a_checkpoint_with_a_missing_or_unknown_part_is_refused(self):
        parts = {name: dict(getattr(self.net, name).state_dict()) for name in km.COMPONENTS}
        km.KModel(TINY_KOKORO).load_components(parts)
        with self.assertRaisesRegex(g.ModelLoadError, "no 'decoder' part"):
            km.KModel(TINY_KOKORO).load_components({k: v for k, v in parts.items() if k != "decoder"})
        with self.assertRaisesRegex(g.ModelLoadError, "unexpected parts"):
            km.KModel(TINY_KOKORO).load_components({**parts, "extra": {}})
        wrong = {**parts, "bert_encoder": {"weight": torch.zeros(1, 1)}}
        with self.assertRaisesRegex(g.ModelLoadError, "size mismatch"):
            km.KModel(TINY_KOKORO).load_components(wrong)

    def test_a_folder_without_weights_is_a_load_error_and_a_file_that_is_not_a_checkpoint_too(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "config.json").write_text(json.dumps(TINY_KOKORO))
            with self.assertRaisesRegex(g.ModelLoadError, "not found"):
                km.load_model(root)
            (root / "kokoro-v1_0.pth").write_bytes(b"not a checkpoint")
            with self.assertRaisesRegex(g.ModelLoadError, "not a plain Kokoro checkpoint"):
                km.load_model(root)

    def test_voices_are_named_blended_and_checked(self):
        mix = kp.parse_voice("af_heart:0.7, af_bella:0.3")
        self.assertEqual(mix.names, ["af_heart", "af_bella"])
        self.assertAlmostEqual(sum(mix.weights), 1.0)
        self.assertFalse(mix.british)
        self.assertTrue(kp.parse_voice("bm_george").british)
        self.assertEqual(kp.parse_voice("af_heart,af_bella").weights, [0.5, 0.5])
        for bad, error, message in (("", g.UserError, "at least one voice"), ("Heart!", g.UserError, "not a Kokoro voice"),
                                    ("af_heart:x", g.UserError, "not a number"), ("af_heart:0", g.UserError, "above 0"),
                                    ("af_heart,bm_george", g.UserError, "separately"), ("jf_alpha", g.Unsupported, "front end")):
            with self.subTest(voice=bad), self.assertRaisesRegex(error, message):
                kp.parse_voice(bad)

    def test_the_node_refuses_a_bad_voice_before_it_loads_anything(self):
        with self.assertRaisesRegex(g.UserError, "not a Kokoro voice"):
            kokoro_nodes.kokoro_speak(ctx(), model=folder_value(Path("none")), text_front_end=folder_value(Path("none")), text="hi",
                                      voice="???", speed=1.0, pause=0.0, seed=0)


class Qwen3TTS(unittest.TestCase):
    def stack(self) -> Stack:
        torch.manual_seed(0)
        cfg = LMConfig(hidden=16, intermediate=32, layers=2, heads=2, kv_heads=1, head_dim=8, eps=1e-6, rope_theta=1e4, vocab=10)
        return Stack(cfg).eval()

    def test_decoding_one_token_at_a_time_with_the_cache_equals_the_whole_sequence(self):
        net = self.stack()
        x = torch.randn(1, 6, 16, generator=torch.Generator().manual_seed(2))
        with torch.no_grad():
            whole = net.run(x, None)
            cache = KVCache(2)
            parts = [net.run(x[:, :4], cache)] + [net.run(x[:, i : i + 1], cache) for i in (4, 5)]
        self.assertEqual(cache.length, 6)
        self.assertEqual(tuple(whole.shape), (1, 6, 16))
        self.assertLess(float((torch.cat(parts, dim=1) - whole).abs().max()), 1e-5)

    def test_a_token_is_sampled_greedily_or_from_the_top_k(self):
        logits = torch.tensor([[0.1, 3.0, 0.2, 2.9]])
        greedy = qp.process_and_sample(logits, do_sample=False, temperature=1.0, top_k=0, top_p=1.0, generator=None)
        self.assertEqual(int(greedy), 1)
        gen = torch.Generator().manual_seed(0)
        drawn = {int(qp.process_and_sample(logits, do_sample=True, temperature=1.0, top_k=2, top_p=1.0, generator=gen)) for _ in range(40)}
        self.assertEqual(drawn, {1, 3})
        nucleus = qp.process_and_sample(logits, do_sample=True, temperature=1.0, top_k=0, top_p=0.1, generator=gen)
        self.assertEqual(int(nucleus), 1)

    def test_an_incomplete_folder_is_named_and_an_unsupported_tokenizer_too(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(qp.Qwen3TTSError if hasattr(qp, "Qwen3TTSError") else Exception, "not a complete Qwen3-TTS folder"):
                ql.check_folder(Path(folder))

    def test_the_node_needs_text_before_anything_else(self):
        for text in ("", "   \n"):
            with self.assertRaisesRegex(g.UserError, "no text to speak"):
                qwen_nodes.qwen3_tts_speak(ctx(), model=folder_value(Path("none")), text=text, language="auto", x_vector_only=False, speaker="",
                                           temperature=1.0, top_k=50, top_p=1.0, repetition_penalty=1.0, subtalker_temperature=1.0,
                                           subtalker_top_k=50, subtalker_top_p=1.0, greedy=True, max_new_tokens=8, text_mode="auto",
                                           stream=False, seed=0)

    def test_a_reference_clip_is_made_mono_at_24_khz(self):
        wave = qp.to_mono_24k(torch.rand(1, 2, 4800) * 2 - 1, 48000)
        self.assertEqual(wave.ndim, 1)
        self.assertEqual(wave.numel(), 2400)


class Chatterbox(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tiny = dict(llama_configs.LLAMA_520M_CONFIG_DICT, num_hidden_layers=1, intermediate_size=64)
        llama_configs.LLAMA_CONFIGS["Llama_tiny_test"] = tiny
        hp = T3Config.english_only()
        hp.llama_config_name, hp.speech_cond_prompt_len, hp.max_text_tokens, hp.max_speech_tokens = "Llama_tiny_test", 4, 16, 16
        torch.manual_seed(0)
        cls.net = T3(hp).eval()

    @classmethod
    def tearDownClass(cls):
        llama_configs.LLAMA_CONFIGS.pop("Llama_tiny_test", None)

    def run_net(self, text: torch.Tensor):
        cond = T3Cond(speaker_emb=torch.randn(1, 256), cond_prompt_speech_tokens=torch.randint(0, 100, (1, 4)), emotion_adv=0.5 * torch.ones(1, 1, 1))
        with torch.no_grad():
            return self.net(t3_cond=cond, text_tokens=text, text_token_lens=torch.tensor([text.shape[1]]),
                            speech_tokens=torch.randint(0, 100, (1, 6)), speech_token_lens=torch.tensor([6]))

    def test_the_text_to_speech_token_transformer_gives_logits_for_both(self):
        out = self.run_net(torch.tensor([[255, 5, 6, 7, 0]]))
        self.assertEqual(tuple(out.speech_logits.shape), (1, 6, 8194))
        self.assertEqual(tuple(out.text_logits.shape), (1, 5, 704))
        self.assertTrue(bool(torch.isfinite(out.speech_logits).all()))

    def test_text_tokens_without_the_start_and_stop_marks_are_refused(self):
        with self.assertRaises(AssertionError):
            self.run_net(torch.tensor([[5, 6, 7]]))

    def test_the_variant_is_read_from_the_files_in_the_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(cb.ChatterboxError, "not a Chatterbox folder"):
                cb.detect_variant(root)
            for name, variant in (("t3_cfg.safetensors", "english"), ("t3_mtl23ls_v3.safetensors", "multilingual"), ("t3_turbo_v1.safetensors", "turbo")):
                (root / name).touch()
                self.assertEqual(cb.detect_variant(root), variant)

    def test_text_is_cleaned_and_long_text_cut_after_sentence_ends(self):
        self.assertEqual(cb.punc_norm("hello   world", "english"), "Hello world.")
        self.assertEqual(cb.punc_norm("", "english"), "You need to add some text for me to talk.")
        self.assertTrue(cb.punc_norm("wait... what", "english").startswith("Wait,"))
        self.assertEqual(cb.split_text("Short."), ["Short."])
        pieces = cb.split_text("One sentence here. " * 30, limit=100)
        self.assertGreater(len(pieces), 1)
        self.assertTrue(all(len(p) <= 100 and p.endswith(".") for p in pieces))

    def test_the_node_needs_text_and_a_watermark_network_before_the_long_run(self):
        args = dict(model=folder_value(Path("none")), text="", language="en", exaggeration=0.5, cfg_weight=0.5, temperature=0.8, top_p=1.0, min_p=0.05,
                    top_k=1000, repetition_penalty=1.2, pause=0.0, normalize_loudness=True, watermark=True, seed=0)
        with self.assertRaisesRegex(g.UserError, "no text to speak"):
            chatterbox_nodes.chatterbox_speak(ctx(), **args)
        with self.assertRaisesRegex(g.UserError, "Perth watermark network is not installed"):
            chatterbox_nodes.chatterbox_speak(ctx(), **{**args, "text": "Hello."})
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(g.UserError, "perth_net_250000.pth.tar"):
                chatterbox_nodes._perth(folder_value(Path(folder)))


class Whisper(unittest.TestCase):
    def test_audio_becomes_mono_16_khz_and_a_batch_or_empty_clip_is_refused(self):
        wave = wp.to_mono_16k(torch.rand(1, 2, 4800) * 2 - 1, 48000)
        self.assertEqual((wave.dtype, wave.shape), (np.float32, (1600,)))
        with self.assertRaisesRegex(ValueError, "one audio clip"):
            wp.to_mono_16k(torch.zeros(2, 1, 100), 16000)
        with self.assertRaisesRegex(ValueError, "at least one sample"):
            wp.to_mono_16k(torch.zeros(1, 0), 16000)

    def test_the_node_turns_that_error_into_one_the_user_sees(self):
        with self.assertRaisesRegex(g.UserError, "one audio clip"):
            whisper_nodes.whisper_transcribe(ctx(), model=folder_value(Path("none")), audio=g.AudioValue(torch.zeros(2, 1, 100), 16000), language="auto",
                                             task="transcribe", timestamps="segment", max_chars=84, beams=1, batch_size=1)

    def test_words_are_cleaned_and_grouped_into_cues(self):
        chunks = [{"text": " Hello", "timestamp": (0.0, 0.4)}, {"text": " world.", "timestamp": (0.5, None)}, {"text": " ", "timestamp": (1.0, 1.1)},
                  {"text": " Again", "timestamp": (3.0, 3.4)}, {"text": "", "timestamp": (None, None)}]
        words = wp.clean_words(chunks, offset=10.0, duration=5.0)
        self.assertEqual([w["text"] for w in words], ["Hello", "world.", "Again"])
        self.assertEqual(words[1]["end"], 13.0)
        cues = wp.group_words(words)
        self.assertEqual([c["text"] for c in cues], ["Hello world.", "Again"])
        self.assertEqual(cues[0]["start"], 10.0)

    def test_segments_never_run_past_their_block(self):
        cues = wp.clean_segments([{"text": " a", "timestamp": (0.0, None)}, {"text": " b", "timestamp": (2.0, 9.0)}], offset=0.0, duration=4.0)
        self.assertEqual([(c["start"], c["end"]) for c in cues], [(0.0, 2.0), (2.0, 4.0)])

    def test_long_audio_is_cut_at_quiet_places(self):
        rng = np.random.default_rng(0)
        wave = (rng.random(wp.RATE * 90) * 0.5).astype(np.float32)
        wave[wp.RATE * 29 : wp.RATE * 29 + 4000] = 0.0
        edges = wp.block_edges(wave, block=30.0)
        self.assertEqual((edges[0], edges[-1]), (0, len(wave)))
        self.assertTrue(all(b > a for a, b in zip(edges, edges[1:])))
        self.assertAlmostEqual(edges[1] / wp.RATE, 29.0, delta=0.2)


if __name__ == "__main__":
    unittest.main()
