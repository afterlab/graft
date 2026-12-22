"""MOSS-SoundEffect v2.0 on tiny random weights of our own: the DiT and the DAC decoder against the release's own code
(tests/moss_sfx_reference.py), the release's key names, the schedule against the release's scheduler and Graft's Sampler, the
weights-only read of the DAC pickle, the prompt text and the nodes' edges.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-music/tests`."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import torch

import moss_sfx_reference as ref
from graft_music.moss_sfx import dac, dit, family, loaders, text

TINY = {"dim": 256, "in_dim": 16, "patch": 1, "layers": 3, "heads": 2, "ffn_dim": 384, "text_dim": 64, "freq_dim": 256, "out_dim": 16}


def randomize(module: torch.nn.Module, seed: int = 0) -> None:
    """Every parameter random (norm scales around 1, tables and biases non-zero) so a wrong name or a skipped term shows."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            scale = 0.08 if p.dim() > 1 else 0.05
            p.copy_(torch.randn(p.shape, generator=gen) * scale + (1.0 if "norm" in name and name.endswith("weight") else 0.0))


def tiny_dit() -> dit.Network:
    net = dit.Network(TINY)
    randomize(net, 3)
    return net.eval()


def reference_of(net: dit.Network) -> ref.WanAudioModel:
    """The release's model holding the same weights, loaded through the release's own diffusers-to-release key map."""
    c = TINY
    model = ref.WanAudioModel(in_dim=c["in_dim"], out_dim=c["out_dim"], text_dim=c["text_dim"], freq_dim=c["freq_dim"], eps=1e-6, patch_size=(1,),
                              has_image_input=False, dim=c["dim"], ffn_dim=c["ffn_dim"], num_heads=c["heads"], num_layers=c["layers"],
                              vae_type="dac")
    result = model.load_state_dict(ref._convert_hf_dit_state_dict(dict(net.state_dict())))
    assert not result.missing_keys and not result.unexpected_keys, result
    return model.eval()


class Network(unittest.TestCase):
    def test_the_dit_equals_the_release_code_on_tiny_weights(self):
        net = tiny_dit()
        model = reference_of(net)
        gen = torch.Generator().manual_seed(1)
        x, ctx = torch.randn(2, 16, 21, generator=gen), torch.randn(2, 12, 64, generator=gen)
        t = torch.tensor([830.0, 120.0])
        with torch.no_grad():
            ours, theirs = net(x, t, ctx), model(x, t, ctx)
        self.assertEqual(ours.shape, (2, 16, 21))
        self.assertLess(float((ours - theirs).abs().max()), 2e-5)

    def test_the_names_are_the_release_names_and_the_config_comes_from_the_shapes(self):
        net = tiny_dit()
        shapes = {k: tuple(v.shape) for k, v in net.state_dict().items()}
        self.assertIn("blocks.0.attn1.to_out.0.weight", shapes)
        self.assertIn("blocks.2.ffn.net.0.proj.weight", shapes)
        self.assertIn("condition_embedder.text_embedder.linear_1.weight", shapes)
        self.assertEqual(dit.config_from_shapes(shapes), TINY)
        self.assertEqual(dit.is_moss_dit(shapes), "")
        self.assertEqual(dit.is_moss_dit({"transformer." + k: v for k, v in shapes.items()}), "transformer.")
        self.assertIsNone(dit.is_moss_dit({"blocks.0.self_attn.q.weight": (1, 1)}))
        self.assertEqual(len(shapes), 15 + 27 * TINY["layers"])

    def test_a_longer_latent_runs_and_the_padding_rows_of_the_prompt_count(self):
        net = tiny_dit()
        gen = torch.Generator().manual_seed(2)
        x, ctx = torch.randn(1, 16, 40, generator=gen), torch.randn(1, 8, 64, generator=gen)
        with torch.no_grad():
            a = net(x, torch.tensor([500.0]), ctx)
            ctx2 = torch.cat([ctx, torch.zeros(1, 4, 64)], dim=1)  # zero rows are not ignored: the cross attention reads them
            b = net(x, torch.tensor([500.0]), ctx2)
        self.assertGreater(float((a - b).abs().max()), 1e-4)

    def test_bf16_weights_keep_the_result_close(self):
        net = tiny_dit()
        small = dit.build(TINY, {k: v.clone() for k, v in net.state_dict().items()}, torch.bfloat16)
        self.assertEqual(small.blocks[0].attn1.to_q.weight.dtype, torch.bfloat16)
        self.assertEqual(small.blocks[0].scale_shift_table.dtype, torch.float32)
        gen = torch.Generator().manual_seed(4)
        x, ctx = torch.randn(1, 16, 16, generator=gen), torch.randn(1, 8, 64, generator=gen)
        with torch.no_grad():
            full, half = net(x, torch.tensor([300.0]), ctx), small(x, torch.tensor([300.0]), ctx)
        self.assertLess(float((full - half).abs().max()) / float(full.abs().max()), 0.05)

    def test_build_refuses_a_file_of_another_layout(self):
        with self.assertRaisesRegex(ValueError, "not a MOSS-SoundEffect layout"):
            dit.build(TINY, {"patch_embedding.weight": torch.zeros(256, 16, 1)}, torch.float32)


class Schedule(unittest.TestCase):
    def test_the_sigmas_are_the_release_schedulers(self):
        for steps in (100, 30, 7):
            s = ref.FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
            s.set_timesteps(steps, denoising_strength=1.0, shift=5.0)
            self.assertEqual(dit.moss_sigmas(steps), s.sigmas.tolist())
            self.assertEqual(len(s.timesteps), steps)

    def test_the_shared_sampler_makes_the_same_steps_at_the_default_hundred(self):
        from graft_core.sampling.model_sampling import FlowSchedule
        from graft_core.sampling.schedulers import make_sigmas

        got = make_sigmas(FlowSchedule(None, shift=family.SHIFT), "simple", 100)
        want = torch.tensor(dit.moss_sigmas(100) + [0.0])
        self.assertEqual(len(got), 101)
        self.assertLess(float((got - want).abs().max()), 1e-6)

    def test_the_family_defaults_are_the_cards(self):
        d = family._sampling(family.ARCH)
        self.assertEqual((d.steps, d.cfg, d.shift["shift"], d.kind), (100, 4.0, 5.0, "flow"))


def tiny_dac() -> tuple[ref.Decoder, torch.nn.Conv1d, dict]:
    kwargs = {"latent_dim": 8, "decoder_dim": 32, "decoder_rates": [3, 2, 2], "sample_rate": 48000, "continuous": True}
    decoder = ref.Decoder(kwargs["latent_dim"], kwargs["decoder_dim"], kwargs["decoder_rates"])
    post = torch.nn.Conv1d(8, 8, 1)
    gen = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for p in [*decoder.parameters(), *post.parameters()]:
            p.copy_(torch.randn(p.shape, generator=gen) * 0.2 + (1.0 if p.dim() == 3 and p.shape[0] == 1 and p.shape[2] == 1 else 0.0))
    return decoder.eval(), post, kwargs


def write_dac(path: Path, extra: dict | None = None) -> torch.Tensor:
    decoder, post, kwargs = tiny_dac()
    state = {f"decoder.{k}": v for k, v in decoder.state_dict().items()} | {f"post_quant_conv.{k}": v for k, v in post.state_dict().items()}
    state["encoder.block.0.weight_v"] = torch.zeros(4, 1, 7)  # what the file has besides the decoder: left out
    state["quantizer.quantizers.0.codebook.weight"] = torch.zeros(4, 4)
    torch.save({"state_dict": state, "metadata": {"kwargs": kwargs, "version": "1.0.0"}} | (extra or {}), path)
    z = torch.randn(1, 8, 9, generator=torch.Generator().manual_seed(6))
    with torch.no_grad():
        return decoder(post(z))


class Decoder(unittest.TestCase):
    def test_the_decoder_equals_the_release_code_and_reads_its_pickle_weights_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            want = write_dac(Path(tmp) / "vae.pth")
            state, kwargs = loaders.read_vae(Path(tmp) / "vae.pth")
            net = dac.build(state, kwargs, torch.float32)
        z = torch.randn(1, 8, 9, generator=torch.Generator().manual_seed(6))
        with torch.no_grad():
            got = net.decode(z)
        self.assertEqual(got.shape, (1, 1, 9 * 12))
        self.assertEqual(net.hop, 12)
        self.assertEqual(net.sample_rate, 48000)
        self.assertLess(float((got - want).abs().max()), 1e-5)

    def test_the_family_decode_runs_in_float32_and_checks_for_a_cancel(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_dac(Path(tmp) / "vae.pth")
            state, kwargs = loaders.read_vae(Path(tmp) / "vae.pth")
            net = dac.build(state, kwargs, torch.float32)
        checked = []
        out = family.decode(net, torch.randn(2, 8, 5), check=lambda: checked.append(1))
        self.assertEqual((out.shape, out.dtype, len(checked)), (torch.Size([2, 1, 60]), torch.float32, 1))

    def test_a_pickle_that_holds_code_is_refused_and_nothing_of_it_runs(self):
        class Evil:
            def __reduce__(self):
                return (print, ("RAN",))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vae.pth"
            torch.save({"state_dict": {"decoder.model.0.weight": torch.zeros(1, 1, 1)}, "metadata": {"kwargs": Evil()}}, path)
            out = io.StringIO()
            with contextlib.redirect_stdout(out), self.assertRaisesRegex(Exception, "holds more than weights|cannot be read"):
                loaders.read_vae(path)
        self.assertNotIn("RAN", out.getvalue())

    def test_a_file_that_is_no_dac_is_refused_with_a_sentence(self):
        import graft as g

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vae.pth"
            torch.save({"weights": torch.zeros(2)}, path)
            with self.assertRaisesRegex(g.ModelLoadError, "not the MOSS-SoundEffect DAC file"):
                loaders.read_vae(path)
            torch.save({"state_dict": {"decoder.model.0.weight": torch.zeros(4, 8, 7)}, "metadata": {"kwargs": {"sample_rate": 48000}}}, path)
            state, kwargs = loaders.read_vae(path)
            with self.assertRaises(KeyError):
                dac.build(state, kwargs, torch.float32)

    def test_weight_norm_folds_in_both_spellings(self):
        v, gain = torch.randn(4, 3, 5), torch.rand(4, 1, 1) + 0.5
        old = dac.fold_weight_norm({"c.weight_g": gain, "c.weight_v": v, "c.bias": torch.zeros(4)})
        new = dac.fold_weight_norm({"c.parametrizations.weight.original0": gain, "c.parametrizations.weight.original1": v})
        want = torch.nn.utils.parametrizations.weight_norm(torch.nn.Conv1d(3, 4, 5))
        want.parametrizations.weight.original0.data.copy_(gain)
        want.parametrizations.weight.original1.data.copy_(v)
        self.assertTrue(torch.allclose(old["c.weight"], new["c.weight"]))
        self.assertTrue(torch.allclose(old["c.weight"], want.weight, atol=1e-6))


class Prompt(unittest.TestCase):
    def test_the_duration_is_written_as_trained_and_the_text_cleaned(self):
        self.assertEqual(text.prompt_text("A dog barking loudly in a park.", 10), "A dog barking loudly in a park. duration: 10.0s")
        self.assertEqual(text.prompt_text("  rain \n\n on  a roof ", 2.25), "rain on a roof duration: 2.2s")
        self.assertEqual(text.prompt_text("a &amp;amp; b", 0), "a & b")
        self.assertEqual(text.prompt_text("狗在公园里大声吠叫", 7.5), "狗在公园里大声吠叫 duration: 7.5s")

    def test_an_empty_prompt_is_512_zero_rows_and_a_prompt_is_read_as_written(self):
        from types import SimpleNamespace
        from unittest import mock

        seen = []

        def fake(ctx, clip, recipe, prompts, **_):
            seen.append(recipe.render(prompts[0], None, None).text)
            return SimpleNamespace(embeds=torch.ones(1, 512, 64))

        with mock.patch("graft_core.toolkit.text.encode_with", fake):
            empty = text.encode(None, None, "  ", 5.0)
            full = text.encode(None, None, "Rain (heavy) on [a tin] roof", 2.0)
        self.assertEqual(tuple(empty.shape), (1, 512, 64))
        self.assertEqual(float(empty.abs().max()), 0.0)
        self.assertEqual(float(full.min()), 1.0)
        self.assertEqual(seen[1], "Rain (heavy) on [a tin] roof duration: 2.0s")  # brackets and parentheses stay

    def test_the_recipe_is_the_releases(self):
        r = text.RECIPE
        self.assertEqual((r.padding, r.max_length, r.post, r.taps.layers), ("right", 512, "times_mask", (-1,)))
        self.assertEqual(r.render("x", None, None).text, "x")

    def test_the_vendored_qwen3_tokenizer_reads_the_prompt_as_the_release_does(self):
        from graft_core.text.tokenize import tokenizer

        tok = tokenizer("qwen3")
        ids = tok("A dog barking. duration: 10.0s", add_special_tokens=False)["input_ids"]
        self.assertGreater(len(ids), 5)
        self.assertEqual(tok.pad_token, "<|endoftext|>")


class Latent(unittest.TestCase):
    def test_the_latent_is_thirty_seconds_whatever_is_asked(self):
        import graft as g

        latent, seconds = family.empty_latent(3.04, 2)
        self.assertEqual(tuple(latent.samples.shape), (2, 128, 1500))
        self.assertEqual((seconds, latent.arch, latent.sample_rate), (3.0, "moss_sfx", 48000))
        for bad in (0.0, 30.1, -1):
            with self.assertRaisesRegex(g.UserError, "0.1 to 30 seconds"):
                family.empty_latent(bad)

    def test_the_layout_matches_the_vae(self):
        self.assertEqual(family.LAYOUT.channels, 128)
        self.assertEqual((family.RATE, family.RATE * family.MAX_SECONDS), (50.0, 1500))


if __name__ == "__main__":
    unittest.main()
