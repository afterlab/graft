"""VoxCPM2 without weights: the MiniCPM-4 stack against transformers (LongRoPE, muP), the AudioVAE's folding and streaming, the .pth
reader, the tokenizer, the prompt layouts and the node on a tiny random folder of our own. No GPU, no model file, no network.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-tts/tests`."""

from __future__ import annotations

import contextlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import graft as g
import torch

from graft_tts.voxcpm import loader as vl, net, nodes as vox_nodes, pipeline as vp, vae as vv
from graft_tts.voxcpm.config import LMConfig, ModelConfig, VAEConfig, VoxCPMError
from graft_tts_dev import voxcpm_tiny

PACK = Path(__file__).resolve().parents[1]


def lm_config(**over) -> LMConfig:
    d = voxcpm_tiny.config()["lm_config"] | over
    return LMConfig.read(d)


class Declaration(unittest.TestCase):
    def test_the_node_the_folder_rule_and_the_download_are_declared(self):
        specs = {d.spec["id"]: d.spec for d in g.declarations() if d.spec["id"] == "VoxCPM2Speak"}
        spec = specs["VoxCPM2Speak"]
        self.assertEqual([i["name"] for i in spec["inputs"]][:5], ["model", "text", "voice", "reference", "reference_text"])
        self.assertEqual([o["ty"] for o in spec["outputs"]], ["Audio"])
        rules = [r for table, r in g.decl._PLUGIN_DECLS["model_rules"] if table.startswith("graft_tts.") and r.get("arch") == "voxcpm2"]
        self.assertEqual(len(rules), 1)
        self.assertEqual((rules[0]["kind"], rules[0]["config"]), ("tts", {"architecture": "voxcpm2"}))
        manifest = json.loads((PACK / "graft-plugin.json").read_text(encoding="utf-8"))
        model = next(m for m in manifest["models"] if m["id"] == "voxcpm2")
        self.assertEqual({f["path"] for f in model["files"]}, {"config.json", "model.safetensors", "audiovae.pth", "tokenizer.json",
                                                                "tokenizer_config.json", "special_tokens_map.json"})
        self.assertTrue(all(len(f["sha256"]) == 64 for f in model["files"]))


class Config(unittest.TestCase):
    def test_the_tiny_folder_config_reads_and_another_architecture_is_refused(self):
        cfg = ModelConfig.read(voxcpm_tiny.config())
        self.assertEqual((cfg.lm.head_dim, cfg.residual.layers, cfg.residual.no_rope, cfg.residual.vocab), (8, 1, True, 0))
        self.assertEqual((cfg.encoder.hidden, cfg.encoder.head_dim, cfg.dit.kv_heads, cfg.cfg_rate), (16, 8, 2, 2.0))
        self.assertEqual((cfg.vae.chunk, cfg.vae.decode_chunk), (10, 30))
        with self.assertRaisesRegex(VoxCPMError, "not voxcpm2"):
            ModelConfig.read(voxcpm_tiny.config(architecture="voxcpm"))
        with self.assertRaisesRegex(VoxCPMError, "noise block"):
            VAEConfig.read({"use_noise_block": True})

    def test_mup_scales_the_embeddings_and_the_residual_branches_only_when_the_config_asks(self):
        off, on = lm_config(), lm_config(use_mup=True)
        self.assertEqual((off.embed_scale, off.residual_scale), (1.0, 1.0))
        self.assertEqual(on.embed_scale, 12.0)
        self.assertAlmostEqual(on.residual_scale, 1.4 / 2**0.5)


class Stack(unittest.TestCase):
    def test_longrope_is_transformers_longrope_with_short_and_long_factors(self):
        from transformers import PretrainedConfig
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

        for max_positions in (32, 64):  # equal to the original: the short factors and no scale; twice: the long ones
            cfg = lm_config(max_position_embeddings=max_positions)
            rope = {"rope_type": "longrope", "rope_theta": cfg.rope_theta, "short_factor": list(cfg.short_factor), "long_factor": list(cfg.long_factor),
                    "original_max_position_embeddings": cfg.original_max_positions}
            hf = PretrainedConfig(hidden_size=cfg.hidden, num_attention_heads=cfg.heads, head_dim=cfg.head_dim, max_position_embeddings=max_positions,
                                  original_max_position_embeddings=cfg.original_max_positions, rope_parameters=rope)
            inv, factor = ROPE_INIT_FUNCTIONS["longrope"](hf, torch.device("cpu"), seq_len=max_positions)
            pos = torch.arange(50)
            freqs = pos[:, None].float() * inv[None]
            want = torch.cat([freqs, freqs], dim=-1)
            cos, sin = net.longrope(cfg, pos)
            torch.testing.assert_close(cos, want.cos() * factor, atol=1e-6, rtol=0)
            torch.testing.assert_close(sin, want.sin() * factor, atol=1e-6, rtol=0)
            self.assertEqual(factor == 1.0, max_positions == 32)

    def llama(self, cfg: LMConfig, stack: net.Stack, branch_scale: float = 1.0):
        from transformers import LlamaConfig, LlamaModel

        ref = LlamaModel(LlamaConfig(vocab_size=cfg.vocab, hidden_size=cfg.hidden, intermediate_size=cfg.intermediate, num_hidden_layers=cfg.layers,
                                     num_attention_heads=cfg.heads, num_key_value_heads=cfg.kv_heads, head_dim=cfg.head_dim, rms_norm_eps=cfg.eps,
                                     rope_parameters={"rope_type": "default", "rope_theta": cfg.rope_theta}, max_position_embeddings=64,
                                     attention_bias=False, mlp_bias=False, attn_implementation="eager")).eval()
        state = stack.state_dict()
        for k in list(state):
            if k.endswith(("o_proj.weight", "down_proj.weight")):
                state[k] = state[k] * branch_scale  # muP's scale on a branch is the same as on the branch's last linear layer
        result = ref.load_state_dict(state, strict=False)
        self.assertEqual((result.missing_keys, result.unexpected_keys), ([], []))
        return ref

    def test_the_stack_is_a_llama_stack_and_mup_scales_each_branch(self):
        torch.manual_seed(0)
        for mup in (False, True):
            cfg = lm_config(use_mup=mup, max_position_embeddings=32,
                            rope_scaling={"type": "longrope", "short_factor": [1.0] * 4, "long_factor": [1.0] * 4, "original_max_position_embeddings": 32})
            stack = net.Stack(cfg).eval()
            ref = self.llama(cfg, stack, cfg.residual_scale)
            x = torch.randn(1, 9, cfg.hidden)
            with torch.no_grad():
                want = ref(inputs_embeds=x).last_hidden_state
                torch.testing.assert_close(stack(x), want, atol=1e-5, rtol=1e-5)

    def test_the_cache_gives_what_one_forward_gives_and_refuses_a_second_chunk(self):
        torch.manual_seed(1)
        cfg = lm_config()
        stack = net.Stack(cfg).eval()
        x = torch.randn(1, 9, cfg.hidden)
        with torch.no_grad():
            whole = stack(x)
            cache = net.KVCache(cfg, 12, torch.device("cpu"), torch.float32)
            steps = torch.cat([stack(x[:, :5], cache=cache)] + [stack(x[:, i : i + 1], cache=cache) for i in range(5, 9)], dim=1)
            self.assertEqual(cache.size, 9)
            torch.testing.assert_close(steps, whole, atol=1e-5, rtol=1e-5)
            with self.assertRaisesRegex(ValueError, "one position at a time"):
                stack(x[:, :2], cache=cache)
            with self.assertRaisesRegex(ValueError, "longer than"):
                stack(torch.randn(1, 13, cfg.hidden), cache=net.KVCache(cfg, 12, torch.device("cpu"), torch.float32))

    def test_without_rope_positions_do_not_matter_to_a_bidirectional_stack(self):
        torch.manual_seed(2)
        cfg = replace(lm_config(), no_rope=True)
        stack = net.Stack(cfg).eval()
        x = torch.randn(1, 5, cfg.hidden)
        perm = torch.tensor([3, 0, 4, 1, 2])
        with torch.no_grad():
            torch.testing.assert_close(stack(x[:, perm], causal=False), stack(x, causal=False)[:, perm], atol=1e-5, rtol=1e-5)


class Sampler(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        cfg = ModelConfig.read(voxcpm_tiny.config())
        self.cfm = net.CFM(net.LocalDiT(cfg.dit, cfg.feat_dim), cfg.feat_dim, False).eval()
        self.mu, self.cond, self.noise = torch.randn(1, 2 * cfg.dit.hidden), torch.randn(1, 8, 2), torch.randn(1, 8, 2)

    def test_guidance_one_is_euler_on_the_conditional_velocity_after_a_zero_first_step(self):
        steps = 5
        with torch.no_grad():
            got = self.cfm(self.mu, self.cond, self.noise, steps, 1.0)
            span = torch.linspace(1, 0, steps + 1)
            span = span + (torch.cos(torch.pi / 2 * span) - 1 + span)
            x = self.noise.clone()
            for i in range(steps):
                t, dt = span[i], span[i] - span[i + 1]
                v = torch.zeros_like(x) if i == 0 else self.cfm.estimator(x, self.mu, t[None], self.cond, torch.zeros(1))
                x = x - dt * v
            torch.testing.assert_close(got, x, atol=1e-5, rtol=1e-5)

    def test_guidance_moves_the_result_away_from_the_unconditional_one(self):
        with torch.no_grad():
            a, b = self.cfm(self.mu, self.cond, self.noise, 4, 1.0), self.cfm(self.mu, self.cond, self.noise, 4, 3.0)
        self.assertGreater(float((a - b).abs().max()), 1e-4)


class VAE(unittest.TestCase):
    def test_weight_norm_pairs_fold_into_the_weights_torch_computes(self):
        torch.manual_seed(4)
        for conv in (torch.nn.Conv1d(4, 6, 3), torch.nn.ConvTranspose1d(6, 4, 4, stride=2)):
            wn = torch.nn.utils.weight_norm(conv)
            state = {"c." + k: v for k, v in wn.state_dict().items()}
            folded = vv.fold_weight_norm(state)
            self.assertEqual(set(folded), {"c.weight", "c.bias"})
            torch.testing.assert_close(folded["c.weight"], wn.weight.detach())
        p = torch.nn.utils.parametrizations.weight_norm(torch.nn.Conv1d(4, 6, 3))
        folded = vv.fold_weight_norm(dict(p.state_dict()))
        torch.testing.assert_close(folded["weight"], p.weight.detach())

    def vae(self) -> vv.AudioVAE:
        torch.manual_seed(5)
        v = vv.AudioVAE(ModelConfig.read(voxcpm_tiny.config()).vae).eval()
        for name, p in v.named_parameters():
            if p.dim() >= 2:
                p.data.normal_(0, 0.3)
        return v

    def test_decoding_in_pieces_while_streaming_is_one_decode(self):
        v = self.vae()
        z = torch.randn(1, 8, 13)
        with torch.no_grad():
            whole = v.decode(z)
            self.assertEqual(whole.shape, (1, 13 * 30))
            with v.streaming():
                pieces = torch.cat([v.decode(z[..., a:b]) for a, b in ((0, 1), (1, 4), (4, 5), (5, 13))], dim=-1)
            torch.testing.assert_close(pieces, whole, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(v.decode(z[..., :4]), whole[:, : 4 * 30], atol=1e-5, rtol=1e-5)  # causal: the start is the start
            self.assertTrue(all(m.state is None for m in v.decoder.modules() if hasattr(m, "state")))

    def test_the_encoder_gives_a_frame_per_chunk_and_is_causal(self):
        v = self.vae()
        w = torch.randn(1, 200)
        with torch.no_grad():
            z = v.encode(w)
            self.assertEqual(z.shape, (1, 8, 20))
            torch.testing.assert_close(v.encode(w[:, :100]), z[..., :10], atol=1e-5, rtol=1e-5)


class Pth(unittest.TestCase):
    def test_plain_tensors_load_and_anything_else_is_refused_with_a_sentence(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "audiovae.pth"
            torch.save({"metadata": {"a": 1}, "state_dict": {"x.weight": torch.ones(2)}}, path)
            self.assertEqual(list(vl.read_pth(path)), ["x.weight"])
            torch.save({"x.weight": torch.ones(2)}, path)
            self.assertEqual(list(vl.read_pth(path)), ["x.weight"])
            torch.save({"x.weight": torch.ones(2), "note": "text"}, path)
            with self.assertRaisesRegex(VoxCPMError, "state dict of tensors"):
                vl.read_pth(path)
            torch.save({"state_dict": {"x.weight": torch.ones(2)}, "hook": Unsafe()}, path)
            with self.assertRaisesRegex(VoxCPMError, "not a file of plain tensors"):
                vl.read_pth(path)
            path.write_bytes(b"not a checkpoint")
            with self.assertRaisesRegex(VoxCPMError, "not a file of plain tensors"):
                vl.read_pth(path)


class Unsafe:
    """An object a plain-tensor reader must not rebuild."""


class Tiny(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.folder = voxcpm_tiny.build(Path(cls.dir.name) / "voxcpm2")
        cls.bundle = vl.load_bundle(cls.folder, torch.float32)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_the_folder_loads_and_its_vae_weights_are_the_folded_pairs(self):
        state = vl.read_pth(self.folder / "audiovae.pth")
        stem = "decoder.model.2.block.1"
        torch.testing.assert_close(self.bundle.audio_vae.state_dict()[stem + ".weight"],
                                   torch._weight_norm(state[stem + ".weight_v"], state[stem + ".weight_g"], 0))
        self.assertEqual(self.bundle.dtype, torch.float32)
        self.assertEqual(next(self.bundle.audio_vae.parameters()).dtype, torch.float32)

    def test_an_incomplete_folder_is_named(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "config.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(VoxCPMError, "missing: model.safetensors, tokenizer.json, tokenizer_config.json, audiovae.safetensors or audiovae.pth"):
                vl.check_folder(Path(d))

    def test_chinese_pieces_of_several_characters_are_split_and_no_bos_is_added(self):
        tok = self.bundle.tokenizer
        self.assertIn("\u4f60\u597d", tok.base.tokenize("a \u4f60\u597d"))
        self.assertEqual(tok.pieces("a \u4f60\u597d")[-2:], ["\u4f60", "\u597d"])
        ids = tok("Hi")
        self.assertNotIn(tok.base.bos_token_id, ids)
        self.assertEqual(ids, tok.base.convert_tokens_to_ids(tok.base.tokenize("Hi")))

    def test_the_prompt_of_each_mode(self):
        b, tok = self.bundle, self.bundle.tokenizer
        text = tok("Hi.")
        pr = vp.build_prompt(b, "Hi.")
        self.assertEqual(pr.tokens.tolist(), text + [vp.AUDIO_START])
        self.assertEqual((pr.text_mask.tolist(), pr.audio_mask.sum().item(), pr.target_tokens), ([1.0] * (len(text) + 1), 0, len(text)))
        ref = torch.randn(3, 2, 8)
        pr = vp.build_prompt(b, "Hi.", reference=ref)
        self.assertEqual(pr.tokens.tolist(), [vp.REF_START, 0, 0, 0, vp.REF_END] + text + [vp.AUDIO_START])
        self.assertEqual(pr.audio_mask.tolist()[:5], [0.0, 1.0, 1.0, 1.0, 0.0])
        torch.testing.assert_close(pr.feats[1:4], ref)
        pr = vp.build_prompt(b, "Hi.", reference=ref, prompt_text="Ok ", prompt=ref[:2])
        head = tok("Ok Hi.")
        self.assertEqual(pr.tokens.tolist(), [vp.REF_START, 0, 0, 0, vp.REF_END] + head + [vp.AUDIO_START, 0, 0])
        self.assertEqual(pr.audio_mask.tolist()[-3:], [0.0, 1.0, 1.0])
        self.assertEqual(pr.target_tokens, len(text))
        self.assertEqual(vp.with_voice("Hello.", "  calm, slow "), "(calm, slow)Hello.")
        self.assertEqual(vp.with_voice("Hello.", "(calm)"), "(calm)Hello.")
        self.assertEqual(vp.with_voice("Hello.", ""), "Hello.")

    def test_a_reference_clip_is_padded_to_whole_patches_on_the_side_its_mode_wants(self):
        b = self.bundle
        w = torch.randn(50)
        right, left = vp.encode_clip(b, w, pad_left=False), vp.encode_clip(b, w, pad_left=True)
        self.assertEqual((right.shape, left.shape), ((3, 2, 8), (3, 2, 8)))
        with torch.no_grad():
            z = b.audio_vae.encode(torch.nn.functional.pad(w, (10, 0))[None])[0]
        torch.testing.assert_close(left, z.view(8, -1, 2).permute(1, 2, 0))
        with self.assertRaisesRegex(VoxCPMError, "too short"):
            vp.encode_clip(b, torch.randn(10), pad_left=False)

    def test_streamed_pieces_join_into_the_result_and_a_seed_repeats_it(self):
        pieces = []
        wav = vp.speak(self.bundle, "Hello there.", voice="calm", seed=3, on_audio=pieces.append)
        self.assertGreater(len(pieces), 1)
        torch.testing.assert_close(torch.cat(pieces), wav)
        self.assertEqual(wav.shape[0] % 60, 0)  # whole patches of 2 frames x 30 samples
        torch.testing.assert_close(vp.speak(self.bundle, "Hello there.", voice="calm", seed=3, on_audio=lambda p: None), wav)
        self.assertFalse(torch.equal(vp.speak(self.bundle, "Hello there.", voice="calm", seed=4, on_audio=lambda p: None)[: wav.shape[0]], wav))

    def test_every_mode_runs_and_continuing_a_clip_drops_its_sound(self):
        ref = torch.randn(1600) * 0.1
        for kw in ({}, {"voice": "warm"}, {"reference": ref}, {"reference": ref, "voice": "faster"}, {"reference": ref, "reference_text": "A clip."}):
            pieces = []
            wav = vp.speak(self.bundle, "Hi there.", seed=1, on_audio=pieces.append, **kw)
            torch.testing.assert_close(torch.cat(pieces), wav)
            self.assertGreater(wav.shape[0], 0)
        patches = []

        def fake(*args, **kw):
            patches.append(torch.randn(4, 2, 8))
            return patches[-1]

        with mock.patch.object(vp, "generate", side_effect=fake):
            wav = vp.speak(self.bundle, "Hi there.", seed=1, reference=ref, reference_text="A clip.")
        self.assertEqual(wav.shape[0], 4 * 60)  # the three patches of the clip decoded first are not in the result
        dec = vp.Decoder(self.bundle, None)
        for p in torch.cat([vp.encode_clip(self.bundle, ref, pad_left=True)[-3:], patches[0]]):
            dec.pending.append(p)
        torch.testing.assert_close(wav, dec.finish()[3 * 60 :])

    def test_a_run_that_does_not_stop_is_tried_again_with_the_next_seed_when_not_streaming(self):
        seeds = []

        def fake(b, pr, *, max_patches, generator, **kw):
            seeds.append(generator.initial_seed())
            return torch.zeros(max_patches if len(seeds) < 3 else 5, 2, 8)

        with mock.patch.object(vp, "generate", side_effect=fake):
            wav = vp.speak(self.bundle, "Hi there.", seed=7)
            self.assertEqual((seeds, wav.shape[0]), ([7, 8, 9], 5 * 60))
            seeds.clear()
            vp.speak(self.bundle, "Hi there.", seed=7, on_audio=lambda p: None)
            self.assertEqual(seeds, [7])

    def test_progress_ends_full_and_cancel_stops_between_patches(self):
        seen = []
        vp.speak(self.bundle, "Hello there.", seed=3, progress=lambda i, n: seen.append((i, n)))
        self.assertEqual(seen[-1][0], seen[-1][1])
        self.assertTrue(all(i < n for i, n in seen[:-1]))

        class Stop(Exception):
            pass

        calls = []

        def cancel():
            calls.append(1)
            if len(calls) == 2:
                raise Stop

        with self.assertRaises(Stop):
            vp.speak(self.bundle, "Hello there.", seed=3, cancel=cancel, on_audio=lambda p: None)
        self.assertTrue(all(m.state is None for m in self.bundle.audio_vae.decoder.modules() if hasattr(m, "state")))

    def test_a_prompt_that_leaves_no_room_for_speech_is_a_sentence(self):
        with self.assertRaisesRegex(VoxCPMError, "leave no room"):
            vp.speak(self.bundle, "Hi.", reference=torch.randn(20200))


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
        cls.folder = voxcpm_tiny.build(Path(cls.dir.name) / "voxcpm2")

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def ctx(self, streamed):
        return SimpleNamespace(device=None, models=FakeModels(), progress=lambda *a: None, check_cancelled=lambda: None,
                               stream=lambda port, part: streamed.append((port, part)), log=SimpleNamespace(info=lambda *a: None))

    def run_node(self, streamed=None, **kw):
        args = dict(model=SimpleNamespace(path=str(self.folder), sha256="", name="tiny"), text="Hi there.", voice="", reference=None,
                    reference_text="", cfg=2.0, steps=3, stream=True, seed=0)
        return vox_nodes.voxcpm2_speak(self.ctx([] if streamed is None else streamed), **(args | kw))

    def test_the_node_streams_48_khz_pieces_of_its_result(self):
        streamed = []
        out = self.run_node(streamed)["audio"]
        self.assertEqual((out.sample_rate, tuple(out.waveform.shape[:2])), (48000, (1, 1)))
        self.assertEqual({(p, part.sample_rate) for p, part in streamed}, {("audio", 48000)})
        torch.testing.assert_close(torch.cat([part.waveform.reshape(-1) for _, part in streamed]), out.waveform.reshape(-1))
        none = []
        self.run_node(none, stream=False)
        self.assertEqual(none, [])

    def test_a_reference_of_any_rate_and_layout_is_cloned(self):
        clip = g.AudioValue(torch.randn(1, 2, 2205) * 0.1, 22050)
        out = self.run_node(reference=clip, reference_text="A clip.")["audio"]
        self.assertGreater(out.waveform.shape[-1], 0)

    def test_what_the_user_can_get_wrong_is_a_sentence(self):
        with self.assertRaisesRegex(g.UserError, "no text"):
            self.run_node(text="  ")
        with self.assertRaisesRegex(g.UserError, "connect the clip"):
            self.run_node(reference_text="words")
        with self.assertRaisesRegex(g.UserError, "not a complete VoxCPM2 folder"):
            self.run_node(model=SimpleNamespace(path=str(Path(self.dir.name) / "none"), sha256="", name="none"))


if __name__ == "__main__":
    unittest.main()
