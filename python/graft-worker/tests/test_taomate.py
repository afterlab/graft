"""TaoMate-RefVSR on tiny random weights of our own (CPU): the upsampler, the adapter's names, the release folder, the pipeline's
grid, windows and packed call, and the release's lowercase LoRA factors on MiniMax H3's fused qkv."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PLUGINS = Path(__file__).parents[2] / "plugins"
sys.path[:0] = [str(PLUGINS / "graft-core-nodes" / "src"), str(PLUGINS / "graft-core-nodes" / "dev"), str(PLUGINS / "graft-restore" / "src")]

import graft as g
import graft.manifest
import torch
from safetensors.torch import save_file

from graft_core.families.h3 import config as C
from graft_core.families.h3 import held
from graft_restore.taomate import loaders, lora_keys, pipeline as P
from graft_restore.taomate.upsampler import LatentUpsampler, UpsamplerConfig, config_from

TINY_UP = UpsamplerConfig(latent=24, channels=64, in_blocks=3, out_blocks=3, temporal_every=2, temporal_kernel=5, spatial_kernel=3)


def randomize(module: torch.nn.Module, seed: int = 1, scale: float = 0.05) -> torch.nn.Module:
    gen = torch.Generator().manual_seed(seed)
    for name, w in module.named_parameters():
        noise = torch.randn(w.shape, generator=gen) * scale
        w.data = 1 + noise if name.endswith("weight") and w.ndim == 1 else noise
    return module.eval().requires_grad_(False)


def adapter(rank: int = 4, blocks: int = 2, refiner: int = 2, seed: int = 0) -> dict[str, torch.Tensor]:
    """Release-named factors on the tiny H3 transformer's widths (graft_core_dev.families.h3.TINY: 256 wide, 2 heads of 128)."""
    gen = torch.Generator().manual_seed(seed)
    sizes = {"attn.qkv_proj": (768, 256), "attn.out_proj": (256, 256), "mlp.fc1": (512, 256), "mlp.fc2": (256, 256)}
    out = {}
    for prefix in [f"blocks.{i}" for i in range(blocks)] + [f"token_refiner.blocks.{i}" for i in range(refiner)]:
        for module, (o, i) in sizes.items():
            out[f"{prefix}.{module}.lora_a"] = torch.randn(rank, i, generator=gen) * 0.1
            out[f"{prefix}.{module}.lora_b"] = torch.randn(o, rank, generator=gen) * 0.1
    return out


def folder(root: Path, *, release: str = "1550-raw", upsampler_release: str | None = None, rank: int = 4, **config) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {"model_type": "taomate_refvsr", "base_variant": "Ref2VA", "release": "taomate-refvsr", "adapter_file": "adapter.safetensors",
           "upsampler_file": "upsampler.safetensors", "lora_rank": rank, "lora_alpha": rank, "default_steps": 2, "default_sigma": 0.5,
           "default_scale": 2, "fps": 24, **config}
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    save_file(adapter(rank), str(root / "adapter.safetensors"), metadata={"format": "pt", "release": release})
    save_file({k: v.contiguous() for k, v in randomize(LatentUpsampler(TINY_UP)).state_dict().items()}, str(root / "upsampler.safetensors"),
              metadata={"format": "pt", "release": upsampler_release or release})
    return root


class Upsampler(unittest.TestCase):
    def test_the_release_layout_reads_from_its_shapes(self):
        with torch.device("meta"):
            full = LatentUpsampler(UpsamplerConfig())
        shapes = {k: tuple(v.shape) for k, v in full.state_dict().items()}
        self.assertEqual(len(shapes), 326)  # the release's tensor count
        self.assertEqual(config_from(shapes), UpsamplerConfig())
        self.assertEqual(config_from({k: tuple(v.shape) for k, v in LatentUpsampler(TINY_UP).state_dict().items()}), TINY_UP)

    def test_another_network_is_refused(self):
        with self.assertRaisesRegex(ValueError, "not a TaoMate-RefVSR latent upsampler"):
            config_from({"conv_in.weight": (512, 24, 3, 3, 3), "conv_out.weight": (24, 512, 3, 3, 3)})

    def test_scale_and_the_double_normalisation(self):
        m = randomize(LatentUpsampler(TINY_UP))
        x = torch.randn(1, 24, 3, 4, 6, generator=torch.Generator().manual_seed(2))
        from graft_restore.taomate.upsampler import _table

        mean, std = _table()
        for scale in (2, 3, 4):
            out = m(x, scale)
            self.assertEqual(tuple(out.shape), (1, 24, 3, 4 * scale, 6 * scale))
            torch.testing.assert_close(out, m.segment((x - mean) / std, scale, (3, 4 * scale, 6 * scale)) * std + mean)

    def test_long_clips_run_in_chunks_that_meet(self):
        m = randomize(LatentUpsampler(TINY_UP))
        x = torch.randn(1, 24, 22, 2, 2, generator=torch.Generator().manual_seed(3))
        whole, parts = m(x, 2, chunk=64), m(x, 2, chunk=8)
        self.assertEqual(whole.shape, parts.shape)
        self.assertTrue(torch.isfinite(parts).all())
        # away from the chunk seams the pieces see the same frames as the whole clip except for the norms' statistics
        self.assertLess(float((whole - parts).abs().mean() / whole.abs().mean()), 0.5)


class AdapterNames(unittest.TestCase):
    def test_every_release_key_maps(self):
        shapes = {k: tuple(v.shape) for k, v in adapter().items()}
        rep = lora_keys.check(shapes, 4)
        self.assertTrue(rep.ok, rep.problems)
        self.assertEqual(len(rep.modules), 16)
        self.assertIn("4 blocks", rep.summary().replace("2 blocks and 2 refiner", "4 blocks"))

    def test_problems_are_reported(self):
        shapes = {k: tuple(v.shape) for k, v in adapter().items()}
        shapes["blocks.0.attn.q_norm.lora_a"] = (4, 128)
        del shapes["blocks.1.mlp.fc2.lora_b"]
        rep = lora_keys.check(shapes, 4)
        self.assertFalse(rep.ok)
        text = "\n".join(rep.problems)
        self.assertIn("blocks.0.attn.q_norm.lora_a: not a TaoMate-RefVSR adapter name", text)
        self.assertIn("blocks.1.mlp.fc2: lora_b is missing", text)
        self.assertIn("not rank 8", "\n".join(lora_keys.check({k: tuple(v.shape) for k, v in adapter().items()}, 8).problems))

    def test_sizes_are_checked_against_the_transformer(self):
        shapes = {k: tuple(v.shape) for k, v in adapter().items()}
        net = {f"{m}.weight": (o, i) for m, (o, i) in lora_keys.check(shapes, 4).modules.items()}
        net["blocks.0.mlp.fc1.weight"] = (1024, 256)
        rep = lora_keys.check(shapes, 4, net)
        self.assertEqual(rep.problems, ["blocks.0.mlp.fc1: the adapter is 512x256, the transformer's weight 1024x256"])


class Folder(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="taomate-"))

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_one_release_is_described(self):
        found = loaders.describe(folder(self.tmp / "ok"))
        self.assertEqual(found["release"], "1550-raw")
        self.assertEqual(found["adapter"]["modules"], 16)
        self.assertEqual(UpsamplerConfig.from_json(found["upsampler"]["config"]), TINY_UP)
        module = loaders.load_upsampler(found["upsampler"])
        self.assertIsInstance(module, LatentUpsampler)

    def test_files_of_two_releases_are_refused(self):
        with self.assertRaisesRegex(g.ModelLoadError, "trained as a pair"):
            loaders.describe(folder(self.tmp / "mixed", upsampler_release="step2900-raw"))

    def test_another_base_and_a_missing_file_are_refused(self):
        with self.assertRaisesRegex(g.Unsupported, "Ref2VA only"):
            loaders.describe(folder(self.tmp / "t2va", base_variant="T2VA"))
        root = folder(self.tmp / "gone")
        (root / "upsampler.safetensors").unlink()
        with self.assertRaisesRegex(g.ModelLoadError, "has no upsampler.safetensors"):
            loaders.describe(root)
        with self.assertRaisesRegex(g.ModelLoadError, "has no config.json"):
            loaders.describe(self.tmp)


class Grid(unittest.TestCase):
    def test_frames_go_to_24_fps(self):
        clip = torch.arange(30).float().view(30, 1, 1, 1).expand(30, 2, 2, 3)
        out = P.to_24fps(clip, 30.0)
        self.assertEqual(out.shape[0], 24)
        self.assertEqual(out[:, 0, 0, 0].tolist()[:6], [0, 1, 2, 3, 5, 6])
        self.assertEqual(P.to_24fps(clip[:12], 12.0).shape[0], 24)
        self.assertIs(P.to_24fps(clip, 24.0), clip)

    def test_the_h3_grid_and_the_crop(self):
        g2 = P.grid(24, 480, 854, 2)
        self.assertEqual((g2.padded_frames, g2.padded_height, g2.padded_width), (39, 480, 864))
        self.assertEqual(g2.latent, (12, 30, 54))
        self.assertEqual(g2.out_size, (960, 1708))
        g3 = P.grid(121, 480, 854, 3)
        self.assertEqual((g3.padded_frames, g3.padded_height, g3.padded_width), (124, 480, 864))
        self.assertEqual([d * 3 % 2 for d in g3.latent[1:]], [0, 0])  # x3 latent sides even
        self.assertEqual(P.grid(10, 200, 300, 3).padded_height, 224)  # 13 latents would be odd at x3: 32-pixel grid
        x = P.pad_clip(torch.rand(24, 480, 854, 3), g2)
        self.assertEqual(tuple(x.shape), (1, 3, 39, 480, 864))
        torch.testing.assert_close(x[0, :, 38], x[0, :, 23])
        video = torch.rand(39, 960, 1728, 3)
        self.assertEqual(tuple(P.crop(video, g2, None).shape), (24, 960, 1708, 3))
        self.assertEqual(tuple(P.crop(video, g2, (720, 1280)).shape), (24, 720, 1280, 3))
        with self.assertRaisesRegex(ValueError, "larger than the upscaled clip"):
            P.crop(video, g2, (1440, 2560))
        self.assertEqual(P.parse_size("2560x1440"), (1440, 2560))
        self.assertIsNone(P.parse_size(" "))
        with self.assertRaisesRegex(ValueError, "WIDTHxHEIGHT"):
            P.parse_size("2k")
        with self.assertRaisesRegex(ValueError, "x2, x3 or x4"):
            P.grid(24, 480, 854, 5)

    def test_windows_cover_the_clip_on_latent_groups(self):
        for frames in (12, 17, 37, 62, 72):
            for size in [frames, *P.window_sizes(frames)]:
                spans = P.windows(frames, size)
                self.assertEqual(spans[0][0], 0)
                self.assertEqual(spans[-1][1], frames)
                for (s0, e0), (s1, _e1) in zip(spans, spans[1:]):
                    self.assertEqual(s1 % P.GROUP, 0)
                    self.assertGreaterEqual(e0 - s1, P.OVERLAP)
                for s, e in spans:
                    self.assertEqual((e - s - 2) % P.GROUP, 0)
                    self.assertLessEqual(e - s, size)
                weight = sum(P.ramp(frames, s, e, spans[k - 1][1] if k else None, spans[k + 1][0] if k + 1 < len(spans) else None)
                             for k, (s, e) in enumerate(spans))
                self.assertGreater(float(weight.min()), 0)
        self.assertEqual(P.window_sizes(37), [17, 12])
        self.assertEqual(P.audio_span(0, 12, C.audio_latents(124)), (0, C.audio_latents(39)))
        a, b = P.audio_span(5, 17, C.audio_latents(39))
        self.assertEqual(b, C.audio_latents(39))

    def test_windows_of_a_position_free_step_give_the_whole(self):
        target = torch.randn(1, 24, 37, 4, 4, generator=torch.Generator().manual_seed(4))
        up, noise = torch.randn_like(target), torch.randn_like(target)
        audio = torch.zeros(1, 64, C.audio_latents(124))

        def call(x, a, s, first):  # the exact velocity towards target: x0 = x - s v
            return (x - target) / s

        torch.testing.assert_close(P.denoise(call, up, audio, noise, 0.5, 2), target)
        spans = P.windows(37, 17)
        k = {"i": 0}

        def call_k(x, a, s, first):
            st, en = spans[k["i"] // 2]
            self.assertEqual(first, k["i"] // 2 == 0)
            self.assertEqual(a.shape[-1], P.audio_span(st, en, audio.shape[-1])[1] - P.audio_span(st, en, audio.shape[-1])[0])
            k["i"] += 1
            return (x - target[:, :, st:en]) / s

        torch.testing.assert_close(P.denoise(call_k, up, audio, noise, 0.5, 2, size=17), target)
        self.assertEqual(k["i"], 2 * len(spans))


class DecodeParts(unittest.TestCase):
    def test_parts_meet_and_cover_every_frame(self):
        calls = []

        def decode(z):  # a constant latent decodes to that constant; 5k+2 latents to 17k+5 frames
            calls.append(z.shape[2])
            k = (z.shape[2] - 2) // P.GROUP
            return z[:, :3, :1, :1, :1].mean().expand(1, 3, 17 * k + 5, 4, 4).clone()

        latent = torch.full((1, 24, 22, 2, 2), 0.25)  # 4 groups
        whole = P.decode_parts(decode, latent, 4)
        self.assertEqual(calls, [22])
        parts = P.decode_parts(decode, latent, 2)
        self.assertEqual(calls[1:], [12, 12, 12])
        self.assertEqual(tuple(parts.shape), tuple(whole.shape))
        self.assertEqual(parts.shape[0], 4 * 17 + 5)
        torch.testing.assert_close(parts, torch.full_like(parts, 0.25))
        with self.assertRaisesRegex(ValueError, "at least 2 groups"):
            P.decode_parts(decode, latent, 1)


class Packing(unittest.TestCase):
    def cond(self, hd: bool = True) -> held.Held:
        gen = torch.Generator().manual_seed(5)
        return held.Held(text=torch.randn(1, 7, 64, generator=gen), tags=torch.tensor([1, 1, 0, 0, 0, 1, 1]),
                              pictures=[torch.randn(1, 24, 1, 4, 6, generator=gen), torch.randn(1, 24, 1, 2, 2, generator=gen)],
                              hd=torch.randn(1, 24, 1, 4, 4, generator=gen) if hd else None)

    def test_rows_positions_and_timesteps(self):
        p = held.pack(self.cond(), 12, 4, 4, 20, 0.5, True)
        n_pic, n_hd, n_audio, n_video = 2 * 3 + 1, 4, 40, 12 * 4
        self.assertEqual(p["n_cond"], n_pic + n_hd)
        self.assertEqual(p["cond"].shape[1], n_pic + n_hd)
        total = 7 + n_pic + n_hd + n_audio + n_video
        self.assertEqual(p["positions"].shape[0], total)
        self.assertEqual(p["tags"].shape[0], total)
        self.assertEqual(p["index"].shape[0], total)
        t = p["timesteps"][p["index"]]
        self.assertTrue(torch.allclose(t[7:7 + n_pic + n_hd], torch.tensor(C.KEYFRAME_T)))  # pictures and the HD frame held
        self.assertTrue(torch.all(t[7 + n_pic + n_hd:7 + n_pic + n_hd + n_audio] == 1.0))  # the clip's sound is clean
        self.assertTrue(torch.allclose(t[-n_video:], torch.tensor(0.5)))
        pos = p["positions"]
        hd_pos, first = pos[7 + n_pic:7 + n_pic + n_hd], pos[-n_video:][:4]
        torch.testing.assert_close(hd_pos, first)  # the HD frame sits where the clip's first latent frame is
        self.assertTrue(torch.all(p["tags"][7 + n_pic + n_hd:7 + n_pic + n_hd + n_audio] == 2))

    def test_without_the_hd_frame_and_pictures(self):
        p = held.pack(self.cond(), 12, 4, 4, 20, 0.5, False)
        self.assertEqual(p["n_cond"], 7)
        empty = held.pack(held.Held(text=torch.randn(1, 5, 64), tags=torch.ones(5, dtype=torch.long), pictures=[]), 7, 2, 2, 10, 0.25, True)
        self.assertIsNone(empty["cond"])
        self.assertEqual(empty["positions"].shape[0], 5 + 20 + 7)


class LowercaseFactors(unittest.TestCase):
    """The release's bare lowercase factors (lora_a / lora_b) land as PEFT's lora_A.weight / lora_B.weight do: the fused qkv rows
    [q; k; v] as Graft's module has them, not per head as DiffSynth files keep them."""

    def test_lowercase_names_land_as_peft_names(self):
        from graft_core.families.minimax_dit.network import MiniMaxDiT
        from graft_core.loras import keys, targets as t, vocab
        from graft_core.loras.mapping import plan_file
        from graft_core.loras.targets import TargetIndex, family_of
        from graft_core_dev.families import h3 as harness

        self.assertEqual(keys.file_style(["blocks.0.attn.qkv_proj.lora_a"]), "default")
        shapes = t.weight_shapes(MiniMaxDiT(harness.tiny_config()))
        index = TargetIndex(family_of("h3"), {"model": vocab.vocab_index("transformer", shapes, vocab.VOCABS["minimax_h3"], live="reference")})
        lower = adapter(seed=7)
        plain = {k.replace(".lora_a", ".lora_A.weight").replace(".lora_b", ".lora_B.weight"): v for k, v in lower.items()}
        diffsynth = {k.replace(".lora_a", ".lora_A.default.weight").replace(".lora_b", ".lora_B.default.weight"): v for k, v in lower.items()}
        a, ra = plan_file(lower, {}, index, ("model",))
        b, rb = plan_file(plain, {}, index, ("model",))
        c, _ = plan_file(diffsynth, {}, index, ("model",))
        self.assertTrue(ra.ok and rb.ok, (ra.problems(), rb.problems()))
        self.assertEqual(len(a), 16)

        def runs(planned):
            return {p.name: [(pl.target.module, pl.target.runs) for pl in p.placements] for p in planned}

        self.assertEqual(runs(a), runs(b))
        self.assertNotEqual(runs(a)["model:blocks.0.attn.qkv_proj"], runs(c)["model:blocks.0.attn.qkv_proj"])
        for p in a:
            torch.testing.assert_close(p.adapter.tensors["lora_down.weight"], lower[p.name.split(":", 1)[1] + ".lora_a"])



class Nodes(unittest.TestCase):
    """The two nodes end to end on tiny H3 weights (graft_core_dev.families.h3) and a tiny release folder, in the worker's code path."""

    @classmethod
    def setUpClass(cls):
        from graft_core_dev.families import h3 as harness
        from graft_core_dev.tiny import chain
        from graft_worker import _protocol as p

        cls.tmp = Path(tempfile.mkdtemp(prefix="taomate-nodes-"))
        cls.files = harness.write(cls.tmp / "files", 0, Path(__file__).parents[3])
        cls.picture = harness.INPUT["picture"]
        ref2va = cls.tmp / "files" / "tiny_minimax_h3_ref2va.safetensors"
        ref2va.write_bytes(cls.files["model"].read_bytes())
        cls.files["ref2va"] = ref2va
        cls.folder = folder(cls.tmp / "taomate-refvsr")
        cls.host = chain.host_for(PLUGINS / "graft-restore")
        core = PLUGINS / "graft-core-nodes"
        # the core pack as this process declares it (other tests of the folder may have added declarations in the same process)
        built = graft.manifest.collect(core)
        cls.host.plugins.load(p.PluginLoad(name=built["name"], version=built["version"], root=str(core), manifest_hash=built["manifest_hash"]))

    @classmethod
    def tearDownClass(cls):
        import shutil

        shutil.rmtree(cls.tmp, ignore_errors=True)

    def video(self, frames: int = 6, h: int = 48, w: int = 56, fps: float = 30.0, sound: bool = False):
        from graft_worker import _protocol as p

        gen = torch.Generator().manual_seed(9)
        clip = torch.rand(frames, h, w, 3, generator=gen)
        audio = g.AudioValue(waveform=torch.randn(1, 1, int(frames / fps * 16000), generator=gen) * 0.1, sample_rate=16000) if sound else None
        return p.ValueDesc(ty="Video", repr=p.ValueReprInline(value=g.VideoValue(frames=clip, fps=fps, audio=audio)))

    def steps(self, model: str = "ref2va", **up):
        def f(role, kind, arch="h3"):
            return {"path": str(self.files[role]), "name": self.files[role].name, "kind": kind, "arch": arch}

        return [
            {"id": "load", "node": "LoadMiniMaxH3Model", "inputs": {"file": f(model, "diffusion_model"), "weight_dtype": "auto", "memory_mode": "auto"}},
            {"id": "tao", "node": "LoadTaoMateRefVSR", "inputs": {"model": {"$from": "load.model"},
                                                                  "folder": {"path": str(self.folder), "name": "taomate-refvsr", "kind": "diffusion_model"}}},
            {"id": "te", "node": "LoadTextEncoder", "inputs": {"file": f("text", "text_encoder", "-"), "family": "h3", "weight_dtype": "auto",
                                                               "device": "cpu", "vision": "auto"}},
            {"id": "vae", "node": "LoadVAE", "inputs": {"vae": f("video", "vae"), "dtype": "fp32"}},
            {"id": "avae", "node": "LoadVAE", "inputs": {"vae": f("audio", "vae"), "dtype": "fp32"}},
            {"id": "pic", "node": "LoadImage", "inputs": {"file": {"path": str(self.picture)}}},
            {"id": "up", "node": "TaoMateRefVSRUpscaleVideo", "inputs": {
                "model": {"$from": "tao.model"}, "taomate": {"$from": "tao.taomate"}, "clip": {"$from": "te.clip"}, "vae": {"$from": "vae.vae"},
                "audio_vae": {"$from": "avae.vae"}, "video": up.pop("video", None) or self.video(), "text": "A cup on <Picture 1>.",
                "picture_1": {"$from": "pic.image"}, "hd_frame": {"$from": "pic.image"}, "scale": 2, "size": "", "steps": 2, "sigma": 0.5,
                "seed": 42, **up}},
        ]

    def run_chain(self, steps):
        from graft_core_dev.tiny import chain

        return chain.run(self.host, steps)

    def test_x2_with_a_picture_and_the_hd_frame(self):
        a, b = self.run_chain(self.steps()), self.run_chain(self.steps())
        out = a.outputs["up.video"]
        self.assertTrue(out.finite)
        self.assertEqual(out.shape, (5, 96, 112, 3))  # 6 frames at 30 fps -> 5 at 24 fps, x2, the padding cropped off
        self.assertEqual(out.value.fps, 24.0)
        self.assertEqual(out.hash, b.outputs["up.video"].hash)
        self.assertTrue(any("1 picture(s) and the HD frame" in line for line in a.logs), a.logs[-5:])
        other = self.run_chain(self.steps(seed=7))
        self.assertNotEqual(other.outputs["up.video"].hash, out.hash)

    def test_x3_crop_and_the_sound_passes_through(self):
        steps = self.steps(scale=3, size="120x96", video=self.video(frames=24, fps=24.0, sound=True), hd_frame=None, picture_1=None)
        steps[-1]["inputs"] = {k: v for k, v in steps[-1]["inputs"].items() if v is not None}
        out = self.run_chain(steps).outputs["up.video"]
        self.assertEqual(out.shape, (24, 96, 120, 3))
        self.assertIsNotNone(out.value.audio)
        self.assertEqual(out.value.audio.sample_rate, 16000)

    def test_a_clip_that_does_not_fit_runs_in_windows_and_decodes_in_parts(self):
        from unittest import mock

        steps = self.steps(video=self.video(frames=44, fps=24.0))  # 56 frames on the grid: 17 latent frames
        whole = self.run_chain(steps)
        with mock.patch.object(type(self.host.models), "fits", lambda self, workspace, *entries: False):
            parts = self.run_chain(steps)
        a, b = whole.outputs["up.video"], parts.outputs["up.video"]
        self.assertEqual(a.shape, (44, 96, 112, 3))
        self.assertEqual(b.shape, a.shape)
        self.assertTrue(b.finite)
        self.assertNotEqual(a.hash, b.hash)
        self.assertTrue(any("denoising windows of 12 (39 frames)" in line for line in parts.logs), parts.logs[-6:])
        self.assertFalse(any("denoising windows" in line for line in whole.logs))

    def test_progress_counts_every_step_and_cancel_stops_the_transformer(self):
        from unittest import mock

        self.run_chain(self.steps())
        done = [(m.step, m.total) for m in self.host._sent if getattr(m, "activity", None) == "TaoMate-RefVSR"]
        self.assertEqual(done, [(1, 2), (2, 2)])
        real_run, real_velocity, events, calls = self.host.executor.run, held.velocity, [], []

        def run(msg, cancel):
            events.append(cancel)
            return real_run(msg, cancel)

        def velocity(*args):
            calls.append(1)
            events[-1].set()  # cancelled while the first step runs
            return real_velocity(*args)

        with mock.patch.object(self.host.executor, "run", run), mock.patch("graft_core.packs.h3.held_velocity", velocity):
            with self.assertRaisesRegex(RuntimeError, "Cancelled"):
                self.run_chain(self.steps(seed=11))
        self.assertEqual(len(calls), 1)

    def test_the_fl2va_file_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "T2VA / FL2VA file; TaoMate-RefVSR was trained on Ref2VA"):
            self.run_chain(self.steps(model="model")[:2])

    def test_a_model_without_the_adapter_is_refused(self):
        steps = self.steps()
        steps[-1]["inputs"]["model"] = {"$from": "load.model"}
        with self.assertRaisesRegex(RuntimeError, "does not carry the adapter of this TaoMate folder"):
            self.run_chain(steps)


if __name__ == "__main__":
    unittest.main()
