"""Loxi-Edit: the network and the streaming loop against the release's own code on tiny weights (several chunks, past the point
where the cache starts to move), the cache rule, the folder and context checks, and the fitting of the pictures.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-core-nodes/tests -p test_loxi.py`."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loxi_tiny as tiny  # noqa: E402

import graft as g  # noqa: E402
from graft_core.families.wan.loxi import cache as C, loaders, stream  # noqa: E402
from graft_core.families.wan.loxi.network import LoxiModel  # noqa: E402
from graft_core.families.wan.network import WanConfig, WanModel  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "data" / "loxi_release_tiny.json"


def experts() -> tuple[LoxiModel, LoxiModel]:
    out = []
    for expert in tiny.EXPERTS:
        model = LoxiModel(WanConfig(**tiny.CONFIG)).eval()
        model.load_state_dict(tiny.state(expert, model))
        model.compute_dtype = torch.float32
        out.append(model)
    return out[0], out[1]


def run_tiny() -> tuple[list[torch.Tensor], stream.Stream]:
    high, low = experts()
    given = tiny.inputs()
    gen = torch.Generator().manual_seed(tiny.SEED)
    run = stream.Stream(high, low, given["context"], given["reference"], tiny.HEIGHT, tiny.WIDTH, device=torch.device("cpu"),
                        dtype=torch.float32, noise=lambda shape, dtype: torch.randn(shape, generator=gen, dtype=dtype))
    latents = []
    with torch.inference_mode():
        for index in range(tiny.CHUNKS):
            start = 0 if index == 0 else index + 1
            latents.append(run.chunk(index, given["driving"][:, start:start + (2 if index == 0 else 1)]))
    return latents, run


class ReleaseParity(unittest.TestCase):
    def test_chunks_and_caches_equal_the_release(self):
        import json

        want = json.loads(FIXTURE.read_text(encoding="utf-8"))
        latents, run = run_tiny()
        for index, got in enumerate(latents):
            ref = torch.tensor(want[f"latent.{index}"])
            self.assertEqual(tuple(got.shape), tuple(ref.shape))
            torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5 * float(ref.abs().max()), msg=f"chunk {index}")
        for step, cache in enumerate(run.caches):
            got, ref = tiny.summary(cache.k), want[f"cache.{step}.k"]
            for key in ("proj", "mean"):
                torch.testing.assert_close(torch.tensor(got[key], dtype=torch.float64), torch.tensor(ref[key], dtype=torch.float64), rtol=1e-5, atol=1e-4,
                                           msg=f"cache of step {step}, {key}")

    def test_the_names_are_the_plain_wan_networks(self):
        cfg = WanConfig(**tiny.CONFIG)
        self.assertEqual({k: tuple(v.shape) for k, v in LoxiModel(cfg).state_dict().items()},
                         {k: tuple(v.shape) for k, v in WanModel(cfg).state_dict().items()})


class CacheRule(unittest.TestCase):
    """Which frames a step's cache holds after each chunk (eval_loxi_edit.py's starts 0, 2, 3, ...)."""

    def frames(self, starts: list[int]) -> list[list[int]]:
        n = 1
        cache = C.StepCache(1, n, 1, 1, device=torch.device("cpu"), dtype=torch.float32)
        seen = []
        for chunk, start in enumerate(starts):
            k = torch.tensor([100 * chunk + j for j in range(5 if start == 0 else 2)], dtype=torch.float32).view(1, -1, 1, 1)
            keys, _ = cache.layers(start)[0].update(k, k)
            self.assertEqual(keys.shape[1], 5 if start == 0 else min(3 + start, 8), f"start {start}")
            seen.append([int(v) for v in cache.k[0, 0, :, 0, 0]])
        return seen

    def test_the_window_fills_then_moves(self):
        seen = self.frames([0, 2, 3, 4, 5, 6, 6])
        self.assertEqual(seen[0], [0, 1, 2, 0, 0, 0, 0, 0])  # reference, noise 0 and 1
        self.assertEqual(seen[1], [0, 1, 2, 100, 101, 0, 0, 0])  # chunk 1's noise and driving frame
        self.assertEqual(seen[2], [0, 1, 2, 100, 200, 201, 0, 0])  # over chunk 1's driving frame
        self.assertEqual(seen[4], [0, 1, 2, 100, 200, 300, 400, 401])  # full
        self.assertEqual(seen[5], [0, 1, 100, 200, 300, 400, 500, 501])  # history after its first frame moves on
        self.assertEqual(seen[6], [0, 1, 200, 300, 400, 500, 600, 601])

    def test_steps_one_and_three_give_the_step_before_their_history(self):
        caches = [C.StepCache(1, 2, 1, 1, device=torch.device("cpu"), dtype=torch.float32) for _ in range(4)]
        for i, c in enumerate(caches):
            c.k.fill_(i)
            c.v.fill_(i)
        for i in range(4):
            C.copy_back(caches, i)
        self.assertEqual(caches[0].k[0, 0, :, 0, 0].tolist(), [0, 0, 0, 0] + [1] * 12)
        self.assertEqual(caches[2].k[0, 0, :, 0, 0].tolist(), [2, 2, 2, 2] + [3] * 12)
        self.assertTrue(bool((caches[1].k == 1).all()) and bool((caches[3].k == 3).all()))


class Folder(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp()) / "loxi-edit"

    def write(self, *, context=None, cfg=None, extra=False):
        from safetensors.torch import save_file

        net = WanModel(WanConfig(**(cfg or tiny.CONFIG)))
        for expert in loaders.EXPERTS:
            (self.root / expert).mkdir(parents=True, exist_ok=True)
            save_file({k: v.contiguous() for k, v in net.state_dict().items()}, str(self.root / expert / "diffusion_pytorch_model.safetensors"))
        if extra:
            save_file({"x": torch.zeros(1)}, str(self.root / loaders.EXPERTS[1] / "other.safetensors"))
        np.savez(self.root / loaders.CONTEXT, context=np.zeros((1, 4, tiny.CONFIG["text_dim"]), np.float32) if context is None else context)

    def test_the_release_layout_is_read(self):
        self.write()
        desc = loaders.describe(self.root)
        self.assertEqual(desc["expert"], "high_noise")
        self.assertEqual(desc["low"]["expert"], "low_noise")
        self.assertEqual(Path(desc["path"]).relative_to(self.root).parts, ("high_noise_model", "diffusion_pytorch_model.safetensors"))
        self.assertEqual(loaders.read_context(Path(desc["context"])).shape, (1, 4, tiny.CONFIG["text_dim"]))

    def test_a_pickled_context_is_refused(self):
        self.write(context=np.array([{"a": 1}], dtype=object))
        with self.assertRaisesRegex(g.ModelLoadError, "without pickle"):
            loaders.read_context(self.root / loaders.CONTEXT)

    def test_other_networks_and_layouts_are_refused(self):
        self.write(cfg={**tiny.CONFIG, "in_dim": 36})
        with self.assertRaisesRegex(g.ModelLoadError, "text-to-video"):
            loaders.describe(self.root)
        self.write(extra=True)
        with self.assertRaisesRegex(g.ModelLoadError, "one file per expert"):
            loaders.describe(self.root)
        (self.root / loaders.EXPERTS[1] / "other.safetensors").unlink()
        (self.root / loaders.CONTEXT).unlink()
        with self.assertRaisesRegex(g.ModelLoadError, "replace.npz"):
            loaders.describe(self.root)


class Storages(unittest.TestCase):
    """An expert stored as the Wan loader reads it (GGUF Q8_0, legacy scaled fp8) loads and gives the bf16 file's flow."""

    def test_gguf_and_fp8_experts(self):
        from graft_core_dev.tiny import writers

        root = Path(tempfile.mkdtemp())
        cfg = WanConfig(**{**tiny.CONFIG, "dim": 256, "ffn_dim": 256})  # the files give the heads by Wan's head size, 128
        net = LoxiModel(cfg)
        weights = tiny.state("high", net)
        blocks = [k[: -len(".weight")] for k, v in weights.items() if k.endswith(".weight") and v.ndim == 2 and k.startswith("blocks.")]
        paths = {"bf16": writers.write_safetensors(root / "bf16.safetensors", weights, dtype=torch.bfloat16),
                 "gguf": writers.write_gguf_q8_0(root / "q8.gguf", weights, arch="wan"),
                 "fp8": writers.write_quantized(root / "fp8.safetensors", {f"model.diffusion_model.{k}": v for k, v in weights.items()},
                                                "fp8_legacy", layers=[f"model.diffusion_model.{k}" for k in blocks], style="legacy")}
        given = tiny.inputs()
        out = {}
        for name, path in paths.items():
            self.assertEqual(loaders.check_expert(path, name).config, cfg, name)
            model = loaders.build(str(path), compute_dtype=torch.float32)
            run = stream.Stream(model, model, given["context"], given["reference"], tiny.HEIGHT, tiny.WIDTH, device=torch.device("cpu"),
                                dtype=torch.float32, noise=lambda shape, dtype: torch.ones(shape, dtype=dtype))
            with torch.inference_mode():
                out[name] = run.chunk(0, given["driving"][:, :2])
        for name in ("gguf", "fp8"):
            corr = torch.corrcoef(torch.stack([out[name].flatten(), out["bf16"].flatten()]))[0, 1]
            self.assertGreater(float(corr), 0.99, name)


class Node(unittest.TestCase):
    """Loxi-Edit replace character on tiny networks with a stand-in context: frames, frame rate, sound, side by side, progress, cancel."""

    def call(self, *, cancel_at: int | None = None, **kw):
        import contextlib
        from types import SimpleNamespace

        from graft_core.components.vae import wan as wvae
        from graft_core.families.wan.loxi import nodes

        high, low = experts()
        torch.manual_seed(2)
        vae = wvae.WanVAE(wvae.WanVaeConfig(16, 8, 8, (1, 2, 4, 4), 1, (False, True, True), 3, 3, 3, False, True)).eval()
        root = Path(tempfile.mkdtemp())
        np.savez(root / "replace.npz", context=tiny.inputs()["context"].numpy())
        low_desc = {"loader": loaders.LOADER, "key": "low", "arch": loaders.ARCH, "expert": "low_noise"}
        desc = {"loader": loaders.LOADER, "key": "high", "arch": loaders.ARCH, "expert": "high_noise", "low": low_desc,
                "context": str(root / "replace.npz")}
        modules = {"high": high, "low": low, "vae": vae}
        seen = []

        def check():
            if cancel_at is not None and len(seen) == cancel_at:
                raise g.Cancelled()

        ctx = SimpleNamespace(device=None, log=SimpleNamespace(info=lambda *a: None, warning=lambda *a: None), check_cancelled=check,
                              progress=lambda i, n, *_: seen.append((i, n)), warn=lambda *a: None,
                              models=SimpleNamespace(materialize=lambda h: SimpleNamespace(module=modules[h.key]),
                                                     use=lambda *e, **k: contextlib.nullcontext()))
        frames = torch.rand(14, 24, 40, 3)  # 3 chunks (13 frames); the 14th is left out
        sound = g.AudioValue(waveform=torch.randn(1, 2, 14 * 1000), sample_rate=12000)  # 1000 samples a frame at 12 fps
        args = dict(model=g.ModelHandle(descriptor=desc, key="high", arch=loaders.ARCH), vae=g.ModelHandle(descriptor={}, key="vae", arch="wan21"),
                    video=g.VideoValue(frames=frames, fps=12.0, audio=sound, fps_num=12, fps_den=1),
                    reference=g.ImageValue(tensor=torch.rand(1, 30, 20, 4)), width=32, height=16, seed=43, max_chunks=0, side_by_side=False)
        out = nodes.loxi_edit_replace_character(ctx, **{**args, **kw})["video"]
        return out, seen, frames

    def test_frames_rate_sound_and_progress(self):
        out, seen, _ = self.call()
        self.assertEqual(tuple(out.frames.shape), (13, 16, 32, 3))
        self.assertEqual(out.frames.dtype, torch.uint8)
        self.assertEqual((out.fps, out.fps_num, out.fps_den), (12.0, 12, 1))
        self.assertEqual(out.audio.waveform.shape[-1], 13 * 1000)
        self.assertEqual(seen, [(1, 3), (2, 3), (3, 3)])
        short, seen, _ = self.call(max_chunks=1)
        self.assertEqual(short.frames.shape[0], 5)
        self.assertEqual(seen, [(1, 1)])
        self.assertTrue(torch.equal(short.frames, out.frames[:5]))  # the first chunk does not depend on the ones after it

    def test_side_by_side_puts_the_fitted_driving_frames_on_the_left(self):
        out, _, frames = self.call()
        side, _, _ = self.call(side_by_side=True)
        self.assertEqual(tuple(side.frames.shape), (13, 16, 64, 3))
        self.assertTrue(torch.equal(side.frames[:, :, 32:], out.frames))
        fitted = stream.fit(stream.to_uint8(frames[6]), 16, 32, "crop")
        self.assertTrue(torch.equal(side.frames[6, :, :32], torch.from_numpy(stream.to_uint8(fitted.add(1).div(2).permute(1, 2, 0)))))

    def test_a_cancel_stops_before_the_next_chunk(self):
        with self.assertRaises(g.Cancelled):
            self.call(cancel_at=1)

    def test_sizes_that_are_not_multiples_of_16_are_refused(self):
        with self.assertRaisesRegex(g.UserError, "multiples of 16"):
            self.call(width=40)


class Pictures(unittest.TestCase):
    def test_crop_covers_and_pad_fits_with_white(self):
        wide = np.zeros((20, 40, 3), np.uint8)
        crop, pad = stream.fit(wide, 32, 16, "crop"), stream.fit(wide, 32, 16, "pad")
        self.assertEqual(tuple(crop.shape), (3, 32, 16))
        self.assertTrue(bool((crop == -1).all()))  # scaled to cover: no padding
        self.assertTrue(bool((pad[:, 0] == 1).all()) and bool((pad[:, -1] == 1).all()))  # white above and below
        self.assertTrue(bool((pad[:, 16] == -1).all()))

    def test_chunks_and_frames(self):
        self.assertEqual([stream.chunk_count(n) for n in (4, 5, 8, 9, 365)], [0, 1, 1, 2, 91])
        self.assertEqual([stream.output_frames(c) for c in (1, 2, 91)], [5, 9, 365])
        self.assertEqual([stream.driving_span(k) for k in (0, 1, 2)], [(0, 1), (1, 5), (5, 9)])


if __name__ == "__main__":
    unittest.main()
