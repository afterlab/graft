"""Overtone on tiny random weights of our own: the two networks, the Mid/Side cubic STFT, the flow sampler and the overlap-add against the
release's own code (tests/overtone_reference.py), the sizes read from tensor shapes, the files' checks and the edges of the audio.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-restore/tests`."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import graft as g
import numpy as np
import torch

import overtone_reference as ref
from safetensors.torch import save_file
from graft_restore.overtone import loaders, network, spectral

BASE = network.Config(arch="base", dim=32, depth=2, num_heads=2, ffn_dim=48, t_emb_dim=32, c1=8, c2=16, low_split_256=96, use_gate=True)
SMALL = network.Config(arch="small", dim=32, depth=2, num_heads=2, ffn_dim=48, t_emb_dim=32, base_ch=8)
REAL_BASE = network.Config(arch="base", dim=384, depth=8, num_heads=6, ffn_dim=1024)
REAL_SMALL = network.Config(arch="small", dim=320, depth=6, num_heads=5, ffn_dim=896)


def randomize(module: torch.nn.Module, seed: int = 0) -> torch.nn.Module:
    """Every parameter random, the ones the release starts at zero too, so that a wrong name or a skipped term shows."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * (0.1 if p.dim() > 1 else 0.05) + (1.0 if "norm" in name and name.endswith("weight") else 0.0))
    return module.eval()


def release_model(cfg: network.Config) -> ref.OvertoneFlowModel:
    c = cfg.to_json()
    window = cfg.time_window
    if cfg.arch == "base":
        rc = ref.BaseConfig(c1=cfg.c1, c2=cfg.c2, dim=cfg.dim, depth=cfg.depth, num_heads=cfg.num_heads, ffn_dim=cfg.ffn_dim, t_emb_dim=cfg.t_emb_dim,
                            in_channels=cfg.in_channels, low_split_256=cfg.low_split_256, use_gate=cfg.use_gate, time_window=window)
    else:
        rc = ref.SmallConfig(base_ch=cfg.base_ch, dim=cfg.dim, depth=cfg.depth, num_heads=cfg.num_heads, ffn_dim=cfg.ffn_dim,
                             t_emb_dim=cfg.t_emb_dim, in_channels=cfg.in_channels, time_window=window)
    assert c["arch"] == rc.arch
    return ref.OvertoneFlowModel(rc)


def pair(cfg: network.Config, seed: int = 1) -> tuple[torch.nn.Module, ref.OvertoneFlowModel]:
    """Our network and the release's holding the same random weights (the release's names are ours)."""
    ours = randomize(network.build(cfg), seed)
    model = release_model(cfg).eval()
    result = model.net.load_state_dict(ours.state_dict())
    assert not result.missing_keys and not result.unexpected_keys, result
    return ours, model


def tone(seconds: float, rate: int = 48000, channels: int = 2, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    t = torch.arange(int(seconds * rate)) / rate
    base = 0.3 * torch.sin(2 * torch.pi * 220 * t) + 0.1 * torch.sin(2 * torch.pi * 3100 * t)
    return torch.stack([base * (1.0 - 0.3 * c) + 0.02 * torch.randn(base.shape, generator=gen) for c in range(channels)])


class Networks(unittest.TestCase):
    def check(self, cfg: network.Config) -> None:
        ours, model = pair(cfg)
        gen = torch.Generator().manual_seed(2)
        x, y = torch.randn(2, 4, 1024, 12, generator=gen), torch.randn(2, 4, 1024, 12, generator=gen)
        t = torch.tensor([0.0, 0.5])
        with torch.no_grad():
            a, b = ours(x, y, t), model.net(x, y, t)
        self.assertEqual(a.shape, x.shape)
        self.assertLess(float((a - b).abs().max()), 1e-5)

    def test_base_equals_the_release(self):
        self.check(BASE)

    def test_base_without_the_gate_equals_the_release(self):
        self.check(network.Config(**{**BASE.__dict__, "use_gate": False}))

    def test_base_with_another_split_equals_the_release(self):
        self.check(network.Config(**{**BASE.__dict__, "low_split_256": 128}))

    def test_small_equals_the_release(self):
        self.check(SMALL)

    def test_a_time_window_equals_the_release(self):
        self.check(network.Config(**{**BASE.__dict__, "time_window": (2, 1)}))
        self.check(network.Config(**{**SMALL.__dict__, "time_window": (3, 0)}))

    def test_the_sizes_come_back_from_the_shapes(self):
        for cfg in (BASE, SMALL, REAL_BASE, REAL_SMALL, network.Config(**{**BASE.__dict__, "use_gate": False, "low_split_256": 64})):
            with torch.device("meta"):
                shapes = {k: tuple(v.shape) for k, v in network.build(cfg).state_dict().items()}
            self.assertTrue(loaders.is_overtone(shapes))
            self.assertEqual(loaders.config_from_shapes(shapes), cfg)

    def test_the_real_sizes_are_the_published_ones(self):
        for cfg, millions in ((REAL_BASE, 30.8), (REAL_SMALL, 18.7)):
            with torch.device("meta"):
                count = sum(p.numel() for p in network.build(cfg).parameters())
            self.assertAlmostEqual(count / 1e6, millions, delta=0.06)


class Signal(unittest.TestCase):
    def test_the_transform_equals_the_release(self):
        wav = tone(0.7)[None]
        spec = ref.CubicSpectralTransform()
        mine = spectral.encode(wav)
        self.assertEqual(mine.shape[:3], (1, 4, 1024))
        self.assertLess(float((mine - spec.encode(wav)).abs().max()), 1e-6)
        self.assertLess(float((spectral.decode(mine, wav.shape[-1]) - spec.decode(mine, wav.shape[-1])).abs().max()), 1e-6)
        self.assertLess(float((spectral.sigma_envelope() - spec.sigma_env).abs().max()), 1e-7)
        a, ga = spectral.rms_normalize(wav)
        b, gb = ref.rms_normalize(wav)
        self.assertTrue(torch.equal(a, b) and torch.equal(ga, gb))

    def test_the_transform_gives_the_sound_back(self):
        wav = tone(0.5)[None]
        again = spectral.decode(spectral.encode(wav), wav.shape[-1])
        self.assertLess(float((again - wav).abs().max()), 0.02)  # the 24 kHz bin is dropped and the compression is rounded

    def test_the_sampler_equals_the_release_for_each_step_count(self):
        for cfg in (BASE, SMALL):
            ours, model = pair(cfg, 4)
            wav = tone(0.6)[None]
            for steps, seed in ((1, 3), (2, 42), (3, 7)):
                with torch.no_grad():
                    a = spectral.enhance_wav(ours, wav, steps, seed)
                    b = model.enhance_wav(wav, steps=steps, solver="euler", seed=seed)
                self.assertEqual(a.shape, wav.shape)
                self.assertLess(float((a - b).abs().max()), 1e-4, (cfg.arch, steps))

    def test_a_seed_and_a_step_count_change_the_result(self):
        ours, _ = pair(BASE, 5)
        wav = tone(0.6)[None]
        a = spectral.enhance_wav(ours, wav, 2, 1)
        self.assertTrue(torch.equal(a, spectral.enhance_wav(ours, wav, 2, 1)))
        self.assertGreater(float((a - spectral.enhance_wav(ours, wav, 2, 2)).abs().max()), 1e-3)
        self.assertGreater(float((a - spectral.enhance_wav(ours, wav, 3, 1)).abs().max()), 1e-3)

    def test_long_audio_in_chunks_equals_the_release(self):
        ours, model = pair(SMALL, 6)
        wav = tone(7.3)  # 4 chunks of 2.72 s with the last one short
        length, hop, spans = spectral.windows(wav.shape[-1])
        self.assertEqual((length, hop, len(spans)), (130048, 97536, 4))
        seen = []
        with torch.no_grad():
            a = spectral.enhance(ours, wav, 2, 11, on_chunk=lambda i, n: seen.append((i, n)))
            b = ref.release_enhance(SimpleNamespace(model=model, device=torch.device("cpu"), dtype=torch.float32), wav.numpy(), steps=2, seed=11)
        self.assertEqual(seen, [(0, 4), (1, 4), (2, 4), (3, 4)])
        self.assertEqual(tuple(a.shape), tuple(wav.shape))
        self.assertLess(float((a - torch.from_numpy(b)).abs().max()), 1e-4)

    def test_audio_that_fits_one_chunk_is_one_chunk(self):
        ours, model = pair(SMALL, 6)
        wav = tone(2.0)
        with torch.no_grad():
            a = spectral.enhance(ours, wav, 2, 5)
            b = ref.release_enhance(SimpleNamespace(model=model, device=torch.device("cpu"), dtype=torch.float32), wav.numpy(), steps=2, seed=5)
        self.assertLess(float((a - torch.from_numpy(b)).abs().max()), 1e-4)

    def test_very_short_audio_keeps_its_length_and_runs(self):
        ours, _ = pair(SMALL, 6)
        for n in (1, 300, 2047, 2048, 5000):
            out = spectral.enhance(ours, tone(n / 48000), 1, 0)
            self.assertEqual(tuple(out.shape), (2, n))
            self.assertTrue(bool(torch.isfinite(out).all()))

    def test_a_tail_of_a_few_samples_is_restored_too(self):
        ours, _ = pair(SMALL, 6)
        n = 130048 + 97536 + 5  # the last chunk holds 5 samples of its own
        out = spectral.enhance(ours, tone(n / 48000)[:, :n], 1, 0)
        self.assertEqual(tuple(out.shape), (2, n))
        self.assertTrue(bool(torch.isfinite(out).all()))

    def test_silence_stays_finite(self):
        ours, _ = pair(SMALL, 6)
        out = spectral.enhance(ours, torch.zeros(2, 20000), 2, 0)
        self.assertTrue(bool(torch.isfinite(out).all()))


class Files(unittest.TestCase):
    def write(self, folder: Path, name: str, cfg: network.Config, meta: dict | None = None, written: dict | None = None, seed: int = 1) -> Path:
        net = randomize(network.build(cfg), seed)
        path = folder / f"{name}.safetensors"
        save_file({k: v.half() for k, v in net.state_dict().items()}, str(path), metadata={"arch": cfg.arch, "sample_rate": "48000", "format": "pt", **(meta or {})})
        if written is not False:
            (folder / f"{name}.json").write_text(json.dumps(written if written is not None else cfg.to_json()), encoding="utf-8")
        return path

    def test_both_files_are_read_by_their_tensors_and_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            for cfg in (BASE, SMALL):
                path = self.write(Path(tmp), cfg.arch, cfg)
                self.assertEqual(loaders.read_config(path), cfg)
                self.assertEqual(loaders.describe(path)["config"]["arch"], cfg.arch)

    def test_the_time_window_comes_from_the_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            windowed = network.Config(**{**BASE.__dict__, "time_window": (4, 2)})
            path = self.write(Path(tmp), "w", BASE, written=windowed.to_json())
            self.assertEqual(loaders.read_config(path).time_window, (4, 2))

    def test_no_json_is_fine_and_a_json_of_another_file_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertEqual(loaders.read_config(self.write(folder, "a", SMALL, written=False)), SMALL)
            other = self.write(folder, "b", SMALL, written={**SMALL.to_json(), "dim": 64})
            with self.assertRaisesRegex(g.ModelLoadError, "not files of one release"):
                loaders.read_config(other)

    def test_a_file_that_says_one_thing_and_holds_another_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(Path(tmp), "x", SMALL, meta={"arch": "base"}, written=False)
            with self.assertRaisesRegex(g.ModelLoadError, "metadata says base"):
                loaders.read_config(path)

    def test_another_file_is_refused_with_a_sentence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "other.safetensors"
            save_file({"blocks.0.self_attn.q.weight": torch.zeros(4, 4)}, str(path))
            with self.assertRaisesRegex(g.ModelLoadError, "other.safetensors: not an Overtone model"):
                loaders.read_config(path)

    def test_the_loader_gives_the_network_with_the_files_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            for cfg in (BASE, SMALL):
                path = self.write(Path(tmp), cfg.arch, cfg, seed=9)
                loaded = loaders.load_from(path, loaders.read_config(path), torch.float32)
                ours = randomize(network.build(cfg), 9)
                gen = torch.Generator().manual_seed(2)
                x = torch.randn(1, 4, 1024, 8, generator=gen)
                t = torch.tensor([0.25])
                with torch.no_grad():  # the file holds fp16: the same weights rounded to half
                    half = network.build(cfg).eval()
                    half.load_state_dict({k: v.half().float() for k, v in ours.state_dict().items()})
                    self.assertLess(float((loaded(x, x, t) - half(x, x, t)).abs().max()), 1e-6)
                self.assertEqual(next(loaded.parameters()).dtype, torch.float32)

    def test_a_missing_tensor_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            net = randomize(network.build(SMALL), 1)
            state = {k: v.half() for k, v in net.state_dict().items() if not k.startswith("blocks.1.")}
            path = Path(tmp) / "short.safetensors"
            save_file(state, str(path), metadata={"arch": "small"})
            with self.assertRaises(g.ModelLoadError):
                loaders.load_from(path, SMALL, torch.float32)


class Nodes(unittest.TestCase):
    def test_a_clip_becomes_48k_stereo_in_range(self):
        from graft_restore.overtone import nodes

        mono = torch.full((1, 22050), 1.4)
        out = nodes._stereo_48k(mono, 22050)
        self.assertEqual(tuple(out.shape), (2, 48000))
        self.assertLessEqual(float(out.abs().max()), 1.0)
        self.assertTrue(torch.equal(out[0], out[1]))
        six = nodes._stereo_48k(torch.randn(6, 4800) * 0.1, 48000)
        self.assertEqual(tuple(six.shape), (2, 4800))


if __name__ == "__main__":
    unittest.main()
