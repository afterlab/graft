"""Stem separation without weights: what the pack declares, both RoFormer networks and HTDemucs on tiny random weights, the
chunked overlap-add around them, the checkpoint reader and the errors a user can cause. No GPU, no model file.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-stems/tests`."""

from __future__ import annotations

import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import graft as g
import torch
from safetensors.torch import save_file

from graft_stems import audio as au, nodes
from graft_stems.demucs import apply, states
from graft_stems.demucs.htdemucs import HTDemucs
from graft_stems.roformer import load as rload, model as rm

SOURCES = ["drums", "bass", "other", "vocals"]


def randomize(module: torch.nn.Module, scale: float = 0.1) -> torch.nn.Module:
    gen = torch.Generator().manual_seed(7)
    for name, p in module.named_parameters():
        p.data = 1 + torch.randn(p.shape, generator=gen) * scale if name.endswith(("gamma", "weight")) and p.ndim == 1 else torch.randn(p.shape, generator=gen) * scale
    return module.eval().requires_grad_(False)


def audio_value(samples: int = 800, channels: int = 2, rate: int = au.RATE) -> g.AudioValue:
    return g.AudioValue(waveform=torch.rand(1, channels, samples, generator=torch.Generator().manual_seed(2)) * 2 - 1, sample_rate=rate)


class Declaration(unittest.TestCase):
    def specs(self) -> dict:
        return {d.spec["id"]: d.spec for d in g.declarations() if d.spec["id"] in ("SeparateStems", "DemucsStems", "Recombine")}

    def test_three_nodes_with_their_outputs(self):
        specs = self.specs()
        self.assertEqual(set(specs), {"SeparateStems", "DemucsStems", "Recombine"})
        self.assertEqual([o["name"] for o in specs["SeparateStems"]["outputs"]], ["stem", "remainder"])
        self.assertEqual([o["name"] for o in specs["DemucsStems"]["outputs"]], nodes.DEMUCS_SOURCES)
        self.assertEqual([o["name"] for o in specs["Recombine"]["outputs"]], ["audio"])
        self.assertEqual(specs["Recombine"]["resources"].get("device"), "cpu")

    def test_each_stem_input_of_recombine_is_optional_with_a_gain(self):
        inputs = {i["name"]: i for i in self.specs()["Recombine"]["inputs"]}
        for name in nodes.DEMUCS_SOURCES:
            self.assertTrue(inputs[name]["optional"])
            self.assertEqual(inputs[f"{name}_gain"]["default"], 0.0)

    def test_both_roformer_layouts_have_a_header_rule(self):
        rules = {r["arch"] for table, r in g.decl._PLUGIN_DECLS["model_rules"] if table == nodes.__name__}
        self.assertEqual(rules, {"bs_roformer", "mel_band_roformer"})


class Roformer(unittest.TestCase):
    def config(self, arch: str, **kw) -> rm.Config:
        common = dict(dim=8, depth=1, heads=2, dim_head=4, n_fft=64, hop_length=16, win_length=64)
        extra = dict(freqs_per_bands=(16, 17)) if arch == "bs_roformer" else dict(num_bands=6)
        return rm.Config(arch=arch, **{**common, **extra, **kw})

    def test_both_layouts_give_a_stem_of_the_input_shape(self):
        for arch in ("bs_roformer", "mel_band_roformer"):
            with self.subTest(arch=arch):
                net = randomize(rm.Roformer(self.config(arch)))
                x = torch.rand(1, 2, 256) * 2 - 1
                y = net(x)
                self.assertEqual(y.shape, x.shape)
                self.assertTrue(bool(torch.isfinite(y).all()))
                self.assertTrue(torch.equal(y, net(x)))

    def test_the_gated_and_mono_variants_run(self):
        net = randomize(rm.Roformer(self.config("bs_roformer", gated=True, stereo=False, freqs_per_bands=(33,), final_norm=False)))
        self.assertEqual(net(torch.rand(1, 1, 192)).shape, (1, 1, 192))

    def test_a_clip_with_the_wrong_channel_count_is_refused(self):
        net = randomize(rm.Roformer(self.config("bs_roformer")))
        with self.assertRaisesRegex(ValueError, "2 channel"):
            net(torch.rand(1, 1, 256))

    def test_mel_bands_cover_every_frequency(self):
        cfg = self.config("mel_band_roformer")
        per_band, idx = rm.mel_bands(cfg)
        self.assertEqual(per_band.shape, (6, 33))
        self.assertTrue(bool(per_band.any(dim=0).all()))
        self.assertEqual(rm.band_dims(cfg), tuple(2 * 2 * int(n) for n in per_band.sum(dim=1).tolist()))


class Checkpoints(unittest.TestCase):
    """A released file is read by its tensor names and shapes: a checkpoint of the smallest layout the reader accepts."""

    def small(self) -> rm.Roformer:
        cfg = rm.Config(arch="bs_roformer", dim=8, depth=1, heads=1, dim_head=64, ff_mult=2, mask_hidden_layers=1, mlp_expansion=2)
        return randomize(rm.Roformer(cfg))

    def test_the_layout_is_read_back_and_the_file_loads_into_a_working_network(self):
        net = self.small()
        state = {k: v.contiguous() for k, v in net.state_dict().items()}
        cfg = rload.detect({k: tuple(v.shape) for k, v in state.items()})
        self.assertEqual((cfg.arch, cfg.dim, cfg.depth, cfg.heads, cfg.ff_mult, cfg.stereo), ("bs_roformer", 8, 1, 1, 2, True))
        self.assertEqual(cfg.freqs_per_bands, rm.DEFAULT_FREQS_PER_BANDS)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tiny.safetensors"
            save_file(state, str(path))
            loaded, meta = rload.build(path)
        self.assertEqual(meta["overlap"], 2)
        x = torch.rand(1, 2, 4096) * 2 - 1
        self.assertTrue(torch.allclose(loaded(x), net(x), atol=1e-5))

    def test_files_that_are_not_roformers_are_refused_with_the_reason(self):
        with self.assertRaisesRegex(g.UserError, "not a BS-RoFormer"):
            rload.detect({"conv.weight": (3, 3)})
        with self.assertRaises(g.Unsupported):
            rload.detect({"band_split.to_features.0.1.weight": (8, 4), "mask_estimators.0.a": (1,), "mask_estimators.1.a": (1,)})
        with self.assertRaises(g.Unsupported):
            rload.detect({"band_split.to_features.0.1.weight": (8, 4), "mask_estimators.0.a": (1,), "layers.0.0.layers.0.0.temperature": (1,)})

    def test_a_torch_file_must_be_a_plain_dictionary_of_tensors(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.pth"
            torch.save({"a": 1}, path)
            with self.assertRaisesRegex(g.ModelLoadError, "does not hold a plain state dict of tensors"):
                rload.build(path)

    def test_a_checkpoint_may_call_nothing_but_the_allow_list(self):
        class Evil:
            def __reduce__(self):
                import os

                return (os.system, ("echo never",))

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "evil.th"
            path.write_bytes(pickle.dumps({"klass": Evil()}))
            with self.assertRaises(states.UnsafeCheckpoint):
                states.load_package(path)


def tiny_demucs() -> HTDemucs:
    return randomize(HTDemucs(SOURCES, channels=4, depth=2, nfft=64, t_layers=2, t_heads=2, t_hidden_scale=2.0, kernel_size=4, stride=2,
                              time_stride=1, norm_starts=2, norm_groups=2, dconv_depth=1, dconv_comp=2, samplerate=2000, segment=1.0), 0.05)


class Demucs(unittest.TestCase):
    def test_a_forward_gives_every_source_the_shape_of_the_mix(self):
        net = tiny_demucs()
        mix = torch.rand(1, 2, 2000) * 2 - 1
        with torch.no_grad():
            out = net(mix)
        self.assertEqual(tuple(out.shape), (1, 4, 2, 2000))
        self.assertTrue(bool(torch.isfinite(out).all()))

    def test_a_long_clip_is_split_in_overlapping_segments_and_cancelled_between_them(self):
        net = tiny_demucs()
        mix = torch.rand(1, 2, 4500) * 2 - 1
        out = apply.apply_model([net], None, mix, shifts=0, overlap=0.25, device=torch.device("cpu"), cancel=lambda: None)
        self.assertEqual(tuple(out.shape), (1, 4, 2, 4500))
        self.assertTrue(bool(torch.isfinite(out).all()))

        def stop():
            raise g.Cancelled()

        with self.assertRaises(g.Cancelled):
            apply.apply_model([net], None, mix, shifts=0, device=torch.device("cpu"), cancel=stop)

    def test_a_bag_averages_by_the_source_weights(self):
        net = tiny_demucs()
        mix = torch.rand(1, 2, 2000) * 2 - 1
        run = lambda weights: apply.apply_model([net, net], weights, mix, shifts=0, device=torch.device("cpu"), cancel=lambda: None)
        same = run(None)
        first_only = run([[1.0] * 4, [0.0] * 4])
        self.assertTrue(torch.allclose(same, first_only, atol=1e-5))

    def test_htdemucs_ft_needs_all_four_files_in_one_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            chosen = root / f"{nodes.FT_SIGNATURES[0]}-abc.th"
            chosen.touch()
            with self.assertRaisesRegex(g.UserError, f"{nodes.FT_SIGNATURES[1]}-\\*.th is missing"):
                nodes._demucs_files(chosen)
            for s in nodes.FT_SIGNATURES[1:]:
                (root / f"{s}-abc.th").touch()
            files, weights = nodes._demucs_files(chosen)
        self.assertEqual(len(files), 4)
        self.assertEqual(weights[2], [0.0, 0.0, 1.0, 0.0])
        self.assertEqual(nodes._demucs_files(Path("elsewhere/955717e8-8726e21a.th")), ([Path("elsewhere/955717e8-8726e21a.th")], None))


class Chunking(unittest.TestCase):
    def test_a_model_that_returns_its_input_gives_the_clip_back_whatever_the_chunking(self):
        mix = torch.rand(2, 1000) * 2 - 1
        for chunk, overlap in ((256, 2), (300, 3), (2000, 1)):
            with self.subTest(chunk=chunk, overlap=overlap):
                seen = []
                out = au.demix(lambda x: x, mix, chunk=chunk, overlap=overlap, device=torch.device("cpu"), cancel=lambda: None,
                               progress=lambda i, n: seen.append((i, n)))
                self.assertEqual(out.shape, mix.shape)
                self.assertLess(float((out - mix).abs().max()), 1e-5)
                self.assertEqual(seen[-1][0], seen[-1][1])

    def test_mono_audio_is_duplicated_and_other_rates_are_resampled(self):
        x = au.to_model_input(audio_value(480, channels=1, rate=4410))
        self.assertEqual(tuple(x.shape), (2, 4800))
        self.assertTrue(torch.equal(x[0], x[1]))
        self.assertEqual(au.to_model_input(audio_value(800, channels=6)).shape[0], 2)


class Errors(unittest.TestCase):
    def test_a_batch_of_clips_is_refused(self):
        batch = g.AudioValue(waveform=torch.zeros(3, 2, 100), sample_rate=au.RATE)
        with self.assertRaisesRegex(g.UserError, "one audio clip"):
            au.to_model_input(batch)

    def test_a_clip_without_samples_is_refused(self):
        with self.assertRaisesRegex(g.UserError, "at least one sample"):
            au.to_model_input(g.AudioValue(waveform=torch.zeros(1, 2, 0), sample_rate=au.RATE))

    def test_recombine_needs_a_stem(self):
        ctx = SimpleNamespace()
        with self.assertRaisesRegex(g.UserError, "at least one stem"):
            nodes.recombine(ctx, prevent_clip=True)

    def test_recombine_mixes_with_gains_and_keeps_a_loud_sum_in_range(self):
        loud = g.AudioValue(waveform=torch.full((1, 2, 100), 0.9), sample_rate=au.RATE)
        out = nodes.recombine(SimpleNamespace(), prevent_clip=True, drums=loud, bass=loud)["audio"]
        self.assertEqual(out.sample_rate, au.RATE)
        self.assertLessEqual(float(out.waveform.abs().max()), 1.0 + 1e-6)
        muted = nodes.recombine(SimpleNamespace(), prevent_clip=False, drums=loud, bass=loud, bass_gain=-96.0)["audio"]
        self.assertAlmostEqual(float(muted.waveform.max()), 0.9, places=3)


if __name__ == "__main__":
    unittest.main()
