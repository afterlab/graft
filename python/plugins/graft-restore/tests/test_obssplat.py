"""ObsSplat on tiny random weights of our own: the network against the release's own pure-PyTorch code (the summaries in
tests/data/obssplat_release_tiny.json, written by obssplat_make_fixture.py from latrixlabs/obs-splat), the memory-bounded paths
against the plain ones, strict FP32 kept to its block, the file and LoRA checks, windows, tiles, regions and scene cuts.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-restore/tests`."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import graft as g
import torch
from safetensors.torch import save_file

import obssplat_tiny as tiny
from graft_restore.obssplat import iart, loaders, lora, nodes, runtime, rvrt
from graft_restore.obssplat.network import ObsSplat, ObsSplatConfig
from graft_restore.obssplat.scale_head import ScaleHead

FIXTURE = Path(__file__).with_name("data") / "obssplat_release_tiny.json"


def tiny_model() -> ObsSplat:
    model = ObsSplat(ObsSplatConfig(**tiny.CONFIG)).eval()
    model.load_state_dict(tiny.state(model))
    return model


def write_file(path: Path, model: ObsSplat, **meta) -> Path:
    metadata = {"format": "obssplat", "format_version": "1", "model_config": json.dumps(model.cfg.to_dict()), "name": "ObsSplat", "version": "t"}
    metadata.update(meta)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(path), metadata=metadata)
    return path


class ReleaseParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.ref = {k: torch.tensor(v["data"], dtype=torch.float32).view(v["shape"]) for k, v in fixture["tensors"].items()}
        cls.meta = fixture["meta"]
        cls.model = tiny_model()

    def same(self, name: str, x: torch.Tensor) -> None:
        """Means and crops (values) to 1e-4 of their scale; a projection to 1e-3: it sums some 10^4 values per item, so the rounding of
        the machine the fixture was not made on adds up there (a clip measured 1.4e-4 and 1.8e-4 of scale on the CI's Linux and Windows
        processors, and moves by up to 3e-5 with the thread count on one machine, while its values stay within 1e-4)."""
        got = tiny.summary(name, x)
        wrong = []
        for key, want in ((k, self.ref[k]) for k in got):
            scale = float(want.abs().max()) + 1e-6
            err = float((got[key].double() - want.double()).abs().max())
            if err >= (1e-3 if key.endswith(".proj") else 1e-4) * scale:
                wrong.append(f"{key}: {err:.3g} (scale {scale:.3g})")
        self.assertEqual(wrong, [])

    def test_the_names_and_shapes_are_the_release_s(self):
        self.assertEqual(tiny.layout(self.model), self.meta["layout"])
        self.assertEqual(len(self.model.state_dict()), int(self.meta["tensors"]))
        self.assertEqual(tiny.CONFIG, json.loads(self.meta["config"]))

    def test_encode_and_render_equal_the_release(self):
        frames, exposure = tiny.clip(*tiny.CLIP), self.ref["exposure"]
        self.same("input", frames)  # the release saw the same clip
        self.assertEqual(float((exposure - tiny.exposure(tiny.CLIP[0])).abs().max()), 0.0)
        with torch.no_grad():
            state = self.model.encode(frames, exposure=exposure)
            self.same("flows.fwd", state.flows.fwd[0])
            self.same("flows.bwd", state.flows.bwd[0])
            self.same("feats", state.feats[0].float())
            for name, (interval, tau, scale) in tiny.TARGETS.items():
                out = self.model.render(state, torch.tensor(interval), torch.tensor(tau), scale=scale)
                self.assertEqual(out.shape[-2:], (tiny.CLIP[1] * scale, tiny.CLIP[2] * scale))
                self.same(f"render.{name}", out)
            unknown = self.model.encode(frames)
            self.same("render.unknown", self.model.render(unknown, torch.tensor([1]), torch.tensor([0.5])))

    def test_a_streamed_clip_equals_the_release(self):
        long = tiny.clip(tiny.LONG, *tiny.CLIP[1:], seed=5)[0]
        self.assertEqual(self.model.windows(tiny.LONG), [(0, 20, 0, 16), (4, 24, 16, 24)])
        video = torch.cat(list(self.model.video(long, 4, 2)))
        self.assertEqual(len(video), (tiny.LONG - 1) * 2 + 1)
        self.same("video", video)


class Paths(unittest.TestCase):
    """The memory-bounded paths give the plain ones' values."""

    def test_streamed_deformable_attention_equals_the_full_one(self):
        gen = torch.Generator().manual_seed(1)
        n, clip, c, h, w, heads, groups = 4, 2, 32, 9, 11, 4, 8
        q = torch.randn(n, 1, c, h, w, generator=gen)
        kv = torch.randn(n // clip, clip, 2 * c, h, w, generator=gen)
        offset = 3 * torch.randn(n, clip * groups * 9 * 2, h, w, generator=gen)
        full = rvrt._deform_attn_full(q, kv, offset, (3, 3), heads, groups, clip)
        streamed = rvrt._deform_attn_streamed(q, kv, offset, (3, 3), heads, groups, clip)
        self.assertLess(float((full - streamed).abs().max()), 1e-5)

    def test_implicit_alignment_in_row_strips_equals_the_whole(self):
        gen = torch.Generator().manual_seed(2)
        warp = iart.ImplicitWarp(16, 4)
        with torch.no_grad():
            for p in warp.parameters():
                p.copy_(torch.randn(p.shape, generator=gen) * 0.2)
        y, x = torch.randn(2, 180, 200, 16, generator=gen), torch.randn(2, 180, 200, 16, generator=gen)
        flow = 4 * torch.randn(2, 180, 200, 2, generator=gen)
        with torch.no_grad():
            strips = warp(y, x, flow)  # 72 000 pixels: in strips
            whole = warp._rows(y.reshape(2, -1, 16), x, flow, 0, 180, 200)
        self.assertLess(float((strips - whole).abs().max()), 1e-5)

    def test_the_scale_head_in_row_strips_equals_the_whole(self):
        gen = torch.Generator().manual_seed(3)
        head = ScaleHead(8)
        with torch.no_grad():
            for p in head.parameters():
                p.copy_(torch.randn(p.shape, generator=gen) * 0.3)
        feats, core = torch.randn(1, 8, 48, 60, generator=gen), torch.rand(1, 3, 192, 240, generator=gen)
        with torch.no_grad():
            strips = head(feats, core, (384, 480))
        with torch.enable_grad():
            whole = head(feats, core, (384, 480)).detach()
        self.assertLess(float((strips - whole).abs().max()), 1e-5)


class StrictFP32(unittest.TestCase):
    def settings(self) -> dict:
        return {name: runtime._backend(name).fp32_precision for name in runtime._BACKENDS if hasattr(runtime._backend(name), "fp32_precision")}

    def test_ieee_inside_the_block_and_the_previous_settings_after_it(self):
        if not hasattr(torch.backends.cuda.matmul, "fp32_precision"):
            self.skipTest("this torch has no fp32_precision settings")
        before = self.settings()
        try:
            torch.backends.cuda.matmul.fp32_precision = "tf32"
            torch.backends.cudnn.conv.fp32_precision = "tf32"
            outside = self.settings()
            with runtime.strict_fp32():
                self.assertTrue(all(v == "ieee" for v in self.settings().values()), self.settings())
            self.assertEqual(self.settings(), outside)
            with self.assertRaises(RuntimeError), runtime.strict_fp32():
                raise RuntimeError("a failed run")
            self.assertEqual(self.settings(), outside)
        finally:
            for name, value in before.items():
                runtime._backend(name).fp32_precision = value


class Files(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        self.model = tiny_model()

    def tearDown(self):
        self.dir.cleanup()

    def test_the_file_describes_and_loads(self):
        path = write_file(self.root / "obssplat.safetensors", self.model)
        d = loaders.describe(path)
        self.assertEqual((d["arch"], d["dtype"], d["config"]["feat_ch"]), ("obssplat", "fp32", 16))
        loaded = loaders.load(d)
        for k, v in self.model.state_dict().items():
            self.assertTrue(torch.equal(loaded.state_dict()[k], v), k)

    def test_other_files_are_refused_with_a_sentence(self):
        cases = {"no format": {"format": "pt"}, "version": {"format_version": "2"},
                 "unknown field": {"model_config": json.dumps({**self.model.cfg.to_dict(), "colour": 1})},
                 "unsupported option": {"model_config": json.dumps({**self.model.cfg.to_dict(), "encoder": "rvrt90"})},
                 "config against the tensors": {"model_config": json.dumps({**self.model.cfg.to_dict(), "decoder_blocks": 3})}}
        for name, meta in cases.items():
            path = write_file(self.root / f"{name}.safetensors", self.model, **meta)
            with self.subTest(name), self.assertRaises(g.ModelLoadError):
                loaders.read_config(path)

    def adapter(self, path: Path, rank: int = 2, alpha: float = 4.0, config: ObsSplatConfig | None = None) -> tuple[Path, dict]:
        gen = torch.Generator().manual_seed(5)
        sd = self.model.state_dict()
        conv, lin = sd["decoder.inp.weight"], sd["encoder.rvrt.deform_align.backward_1.proj_q.weight"]
        tensors = {"decoder.inp.lora_A": torch.randn(rank, conv.shape[1], 1, 1, generator=gen),
                   "decoder.inp.lora_B": torch.randn(conv.shape[0], rank, 1, 1, generator=gen),
                   "encoder.rvrt.deform_align.backward_1.proj_q.lora_A": torch.randn(rank, lin.shape[1], generator=gen),
                   "encoder.rvrt.deform_align.backward_1.proj_q.lora_B": torch.randn(lin.shape[0], rank, generator=gen)}
        meta = {"format": "obssplat_lora", "format_version": "1", "lora_config": json.dumps({"rank": rank, "alpha": alpha}),
                "base_model_config": json.dumps((config or self.model.cfg).to_dict())}
        save_file(tensors, str(path), metadata=meta)
        return path, tensors

    def test_a_lora_merges_in_fp32_as_the_release(self):
        path, t = self.adapter(self.root / "a.lora.safetensors")
        base = self.model.state_dict()
        merged = lora.merge(base, path, 0.5, self.model.cfg)
        factor = 0.5 * 4.0 / 2
        conv = base["decoder.inp.weight"] + torch.einsum("or,rihw->oihw", t["decoder.inp.lora_B"][..., 0, 0], t["decoder.inp.lora_A"]) * factor
        lin_key = "encoder.rvrt.deform_align.backward_1.proj_q"
        lin = base[f"{lin_key}.weight"] + t[f"{lin_key}.lora_B"] @ t[f"{lin_key}.lora_A"] * factor
        self.assertLess(float((merged["decoder.inp.weight"] - conv).abs().max()), 1e-6)
        self.assertLess(float((merged[f"{lin_key}.weight"] - lin).abs().max()), 1e-6)
        self.assertTrue(torch.equal(merged["fusion.embed.0.weight"], base["fusion.embed.0.weight"]))
        model_path = write_file(self.root / "obssplat.safetensors", self.model)
        d = loaders.with_lora(loaders.describe(model_path), path, 0.5, "a")
        self.assertNotEqual(d["key"], loaders.describe(model_path)["key"])
        self.assertTrue(torch.equal(loaders.load(d).state_dict()["decoder.inp.weight"], merged["decoder.inp.weight"]))

    def test_other_adapters_are_refused(self):
        other = ObsSplatConfig(**{**tiny.CONFIG, "decoder_blocks": 3})
        path, _ = self.adapter(self.root / "b.lora.safetensors", config=other)
        with self.assertRaises(ValueError):
            lora.merge(self.model.state_dict(), path, 1.0, self.model.cfg)
        plain = self.root / "c.safetensors"
        save_file({"x.lora_A": torch.zeros(1, 1)}, str(plain), metadata={"format": "pt"})
        with self.assertRaises(g.UserError):
            loaders.with_lora(loaders.describe(write_file(self.root / "m.safetensors", self.model)), plain, 1.0, "c")


class Clips(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_model()

    def test_one_tile_is_the_untiled_clip_and_tiles_cover_the_frame(self):
        frames = tiny.clip(4, 40, 56, seed=9)[0]
        with torch.no_grad():
            plain = torch.cat(list(self.model.video(frames, 4, 2)))
            one = torch.cat(list(runtime.tiled_video(self.model, frames, 4, 2, None, tile=64)))
            tiled = torch.cat(list(runtime.tiled_video(self.model, frames, 4, 2, None, tile=24, overlap=8, halo=4, group=3)))
            region = torch.cat(list(runtime.roi_video(self.model, frames, (8, 10, 30, 40), 8, 1, None, tile=64, halo=4)))
        self.assertTrue(torch.equal(plain, one))
        self.assertEqual(tiled.shape, plain.shape)
        self.assertTrue(bool(torch.isfinite(tiled).all()))
        self.assertEqual(region.shape, (4, 3, 22 * 8, 30 * 8))

    def test_the_memory_plan_counts_the_stitch_buffer(self):
        gib = 1 << 30
        # 832 x 480 at x4 with 22 GiB free of 24: the stitch buffer (a group of 3328 x 1920 float frames, 2 GiB) comes off the free memory
        # first, and the tile is sized from what is left (uncounted, it and its divided copy ran a run out of card memory)
        plan = runtime.memory_plan(480, 832, 4, 22 * gib, 24 * gib)
        frame = 3 * 1920 * 3328 * 4
        self.assertTrue(plan.stitch_on_card)
        self.assertEqual((plan.group, plan.stitch_bytes), (2 * gib // frame, 2 * gib // frame * frame))
        self.assertEqual(plan.tile, runtime.auto_tile(480, 832, 4, 22 * gib - plan.stitch_bytes))
        self.assertEqual(plan.budget, min(6 * gib, (22 * gib - plan.stitch_bytes) // 2))
        small = runtime.memory_plan(136, 240, 8, 22 * gib, 24 * gib)  # one tile; the buffer fits beside it
        self.assertEqual(small.tile, 448)
        tight = runtime.memory_plan(480, 832, 4, 1 * gib, 24 * gib)  # little free memory: stitched on the host, nothing reserved
        self.assertEqual((tight.stitch_on_card, tight.stitch_bytes), (False, 0))
        self.assertEqual(runtime.memory_plan(480, 832, 4, None, None), runtime.MemoryPlan(448, None, False, plan.group, 0))
        self.assertEqual(runtime.memory_plan(480, 832, 4, 22 * gib, 24 * gib, tile=128).tile, 128)

    def test_the_node_stitches_a_window_in_one_group_as_the_release_does(self):
        gib = 1 << 30
        frame = 3 * 1920 * 3328 * 4
        # 832 x 480 at x4, time 2, 22 GiB free of 24: the release stitches up to an eighth of the free memory on the card, so a window's
        # 32 output frames (16 owned x time 2) are one group and each tile is encoded once per window (a 2 GiB group held 28: every tile
        # of the first window was encoded twice)
        plan = runtime.memory_plan(480, 832, 4, 22 * gib, 24 * gib, group_bytes=nodes.GROUP_BYTES)
        self.assertTrue(plan.stitch_on_card)
        self.assertEqual((plan.group, plan.stitch_bytes), (22 * gib // 8 // frame, 22 * gib // 8 // frame * frame))
        self.assertGreaterEqual(plan.group, 32)
        self.assertEqual(plan.tile, 320)
        # on the host the group stays within 2 GiB
        host = runtime.memory_plan(480, 832, 4, 1 * gib, 24 * gib, group_bytes=nodes.GROUP_BYTES)
        self.assertEqual((host.stitch_on_card, host.group, host.stitch_bytes), (False, 2 * gib // frame, 0))
        self.assertEqual(runtime.memory_plan(480, 832, 4, None, None, group_bytes=nodes.GROUP_BYTES).group, 2 * gib // frame)

    def test_shots_and_holds(self):
        diffs = [0.0, 1.0, 1.2, 0.9, 60.0, 1.1, 0.8, 1.0, 1.3, 0.7, 50.0, 1.0]
        self.assertEqual(runtime.shots(diffs), [(0, 4), (4, 10), (10, 12)])
        self.assertEqual(runtime.shots([0.0, 25.0, 25.0, 25.0]), [(0, 4)])  # steady motion is no cut: above the floor but not the median
        self.assertEqual(runtime.hold_counts(1), (0, 0))
        self.assertEqual(runtime.hold_counts(4), (1, 2))
        frames = torch.cat([tiny.clip(3, 16, 24, seed=1)[0], 0.3 * tiny.clip(3, 16, 24, seed=2)[0]])  # a darker second shot
        self.assertEqual(runtime.shots(runtime.luma_diffs(frames)), [(0, 3), (3, 6)])

    def test_regions_and_quantisation(self):
        self.assertIsNone(nodes.parse_roi("", 100, 50))
        self.assertEqual(nodes.parse_roi("0.25, 0.2, 0.75, 0.8", 100, 50), (10, 25, 40, 75))
        self.assertEqual(nodes.parse_roi("10, 5, 60, 45", 100, 50), (5, 10, 45, 60))
        for bad in ("1, 2, 3", "a, b, c, d", "90, 40, 95, 41"):
            with self.subTest(bad), self.assertRaises(g.UserError):
                nodes.parse_roi(bad, 100, 50)
        q = nodes.quantize(torch.tensor([[[[0.0, 0.5 / 255, 1.5 / 255, 2.0]]]]).expand(1, 3, 1, 4))
        self.assertEqual(q.shape, (1, 1, 4, 3))
        self.assertEqual(q[0, 0, :, 0].tolist(), [0, 1, 2, 255])


if __name__ == "__main__":
    unittest.main()
