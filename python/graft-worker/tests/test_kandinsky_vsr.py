"""Kandinsky 6.0 VSR 2.0 on tiny random weights: the SR transformer, the KVAE, the latent upscalers and the pi-Flow sampler
against diffusers' own (Kandinsky6SRTransformer3DModel, Kandinsky6SRVAE, Kandinsky6SRLatentUpscalerBank, PiflowScheduler),
the whole tiled pipeline against Kandinsky6SRPipeline, nabla's mask and its dense fallback, the windows of a long clip, the
bundle folders the loader takes or refuses, and the node (sound passed through, cancel).

Run in a worker environment: python -m unittest discover -s python/graft-worker/tests"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

PLUGINS = Path(__file__).parents[2] / "plugins"
sys.path[:0] = [str(PLUGINS / "graft-core-nodes" / "src"), str(PLUGINS / "graft-restore" / "src")]

import graft as g
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from graft_restore.kandinsky_vsr import config as C, loaders, nabla, nodes, piflow, pipeline
from graft_restore.kandinsky_vsr.dit import SRTransformer
from graft_restore.kandinsky_vsr.kvae import KVAE
from graft_restore.kandinsky_vsr.upscaler import UpscalerBank, unused

DIT = C.DiTConfig(in_dim=4, out_dim=8, time_dim=16, dim=32, ff=48, blocks=2, axes_dims=(4, 6, 6), threshold=0.8, window=(3, 3, 3))
KV = C.KVAEConfig(latent=4, enc=(4, 8, 8, 8, 8), dec=(4, 8, 8, 8, 16), layers=1)
UP = C.UpscalerConfig(scales=(2, 4), in_ch=4, widths=(16, 8, 8), pre=2, mid=1, post=1, adapter=1)
PF = C.PiflowConfig(n_grid=2)
TILES = ((128, 128), (128, 256), (256, 128))


def compiled_semantics(query, key, value, attn_mask=None, **kw):
    """What diffusers' flex call computes when compiled (the release's way): attention over the BlockMask's blocks only.
    Eager flex attention ignores the blocks of a mask without a mask_mod and attends to every key."""
    dense = attn_mask.to_dense().bool()
    full = dense.repeat_interleave(nabla.BLOCK, -2).repeat_interleave(nabla.BLOCK, -1)
    out = F.scaled_dot_product_attention(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attn_mask=full)
    return out.transpose(1, 2)


@contextmanager
def released_attention():
    from unittest import mock

    from diffusers.models.transformers import transformer_kandinsky6_sr as k6

    with mock.patch.object(k6, "dispatch_attention_fn", compiled_semantics), torch.no_grad():
        yield


def randomize(module: torch.nn.Module, seed: int = 0, scale: float = 0.2) -> torch.nn.Module:
    gen = torch.Generator().manual_seed(seed)
    for name, w in module.named_parameters():
        r = torch.randn(w.shape, generator=gen) * scale
        w.data = 1 + r if name.endswith(("gamma", "norm.weight")) else r
    return module.eval().requires_grad_(False)


def reference_dit(state: dict) -> torch.nn.Module:
    from diffusers import Kandinsky6SRTransformer3DModel

    ref = Kandinsky6SRTransformer3DModel(in_visual_dim=DIT.in_dim, out_visual_dim=DIT.out_dim, time_dim=DIT.time_dim, model_dim=DIT.dim,
                                         ff_dim=DIT.ff, num_visual_blocks=DIT.blocks, axes_dims=DIT.axes_dims, scale_factor=DIT.rope_scale,
                                         nabla_threshold=DIT.threshold, nabla_window=DIT.window, tile_sizes=TILES)
    ref.load_state_dict(state)
    return ref.eval().requires_grad_(False)


def reference_vae(state: dict) -> torch.nn.Module:
    from diffusers import Kandinsky6SRVAE

    ref = Kandinsky6SRVAE(latent_channels=KV.latent, encoder_block_out_channels=KV.enc, decoder_block_out_channels=KV.dec,
                          layers_per_block=KV.layers, scaling_factor=KV.scaling)
    ref.load_state_dict(state)
    return ref.eval().requires_grad_(False)


def reference_upscaler(seed: int = 2) -> tuple[torch.nn.Module, dict]:
    from diffusers import Kandinsky6SRLatentUpscalerBank

    ref = randomize(Kandinsky6SRLatentUpscalerBank(in_channels=UP.in_ch, stage_channels=UP.widths, num_pre_blocks=UP.pre,
                                                   num_mid_blocks=UP.mid, num_post_blocks=UP.post, num_x2_adapter_blocks=UP.adapter,
                                                   scales=UP.scales), seed, 0.1)
    return ref, ref.state_dict()


def tiny() -> tuple[SRTransformer, KVAE, UpscalerBank, dict]:
    dit = randomize(SRTransformer(DIT), 0, 0.15)
    vae = randomize(KVAE(KV), 1, 0.15)
    ref_up, state = reference_upscaler()
    up = UpscalerBank(UP)
    up.load_state_dict({k: v for k, v in state.items() if not unused(k, UP)})
    return dit, vae, up.eval(), state


class Networks(unittest.TestCase):
    def test_transformer_equals_diffusers(self):
        dit = randomize(SRTransformer(DIT), 0, 0.15)
        ref = reference_dit(dit.state_dict())
        gen = torch.Generator().manual_seed(1)
        x = torch.randn(1, 3, 16, 24, DIT.in_dim, generator=gen)
        for t in (950.0, 400.0):
            ts = torch.tensor([t])
            ours = dit(x, ts)
            z = torch.zeros(*x.shape[:-1], DIT.in_dim + 1)
            with released_attention():
                theirs = ref(torch.cat([x, z], dim=-1), ts, return_dict=False)[0]
            self.assertEqual(ours.shape, (1, 3, 16, 24, DIT.out_dim))
            self.assertLess(float((ours - theirs).abs().max() / theirs.abs().max()), 1e-4)

    def test_kvae_equals_diffusers_across_segments(self):
        vae = randomize(KVAE(KV), 1, 0.15)
        ref = reference_vae(vae.state_dict())
        video = torch.rand(1, 3, 21, 32, 48, generator=torch.Generator().manual_seed(2)) * 2 - 1  # two segments: 17 + 4 frames
        want = ref.encode(video, return_dict=False)[0].mode()
        for segment in (16, 8, 4, 12):  # the release's 16 and Graft's shorter segments give the same latent
            z = vae.encode(video, segment=segment)
            self.assertEqual(z.shape, (1, KV.latent, 6, 2, 3))
            self.assertLess(float((z - want).abs().max() / want.abs().max()), 1e-5, segment)
        want = ref.decode(z, return_dict=False)[0]
        for segment in (16, 4, 8):
            back = vae.decode(z, segment=segment)
            self.assertEqual(back.shape, (1, 3, 21, 32, 48))
            self.assertLess(float((back - want).abs().max() / want.abs().max()), 1e-5, segment)
        with self.assertRaisesRegex(ValueError, "multiple of 4"):
            vae.decode(z, segment=6)

    def test_latent_upscalers_equal_diffusers_without_the_unused_backbone(self):
        ref, state = reference_upscaler()
        up = UpscalerBank(UP)
        dropped = [k for k in state if unused(k, UP)]
        self.assertTrue(any(k.startswith("_models.0.pre_blocks.") for k in dropped))
        self.assertTrue(all(not k.startswith("_models.1.") or "mid_output_head" in k for k in dropped))
        up.load_state_dict({k: v for k, v in state.items() if k not in dropped})
        z = torch.randn(1, UP.in_ch, 3, 4, 6, generator=torch.Generator().manual_seed(3))
        for s in (2, 4):
            want = ref(z, scale=s, return_dict=False)[0]
            got = up.eval()(z, s)
            self.assertEqual(got.shape, (1, UP.in_ch, 3, 4 * s, 6 * s))
            self.assertLess(float((got - want).abs().max() / want.abs().max()), 1e-5)

    def test_piflow_equals_the_scheduler(self):
        from diffusers import PiflowScheduler

        ref = PiflowScheduler(shift=PF.shift, n_grid=PF.n_grid)
        ref.set_timesteps(2)
        sched = piflow.schedule(PF)
        self.assertTrue(torch.equal(torch.stack([sched.timestep(i, 1000) for i in range(2)]), ref.timesteps))
        gen = torch.Generator().manual_seed(4)
        x = torch.randn(1, 2, 8, 8, 4, generator=gen).to(torch.bfloat16)
        ours = theirs = x
        for i, t in enumerate(ref.timesteps):
            out = torch.randn(1, 2, 8, 8, 4 * PF.n_grid, generator=gen).to(torch.bfloat16)
            ours = piflow.step(PF, sched, i, out, ours)
            theirs = ref.step(out, t, theirs, return_dict=False)[0]
            self.assertTrue(torch.equal(ours, theirs))


class Nabla(unittest.TestCase):
    def test_sliding_tiles_equal_diffusers(self):
        from diffusers.models.transformers.transformer_kandinsky6_sr import sliding_tile_mask

        for shape, window in (((3, 2, 4), (3, 3, 3)), ((5, 3, 3), (11, 7, 7)), ((4, 4, 2), (1, 1, 3))):
            self.assertTrue(torch.equal(nabla.sliding_tile_mask(*shape, window), sliding_tile_mask(*shape, window, torch.device("cpu"))))

    def test_the_mask_and_the_dense_fallback_equal_the_release(self):
        from diffusers.models.transformers.transformer_kandinsky6_sr import nabla_block_mask

        gen = torch.Generator().manual_seed(5)
        q, k, v = (torch.randn(1, 2, 4 * 64, 16, generator=gen) for _ in range(3))
        sta = nabla.sliding_tile_mask(1, 2, 2, (1, 1, 1))
        mask = nabla.block_mask(q, k, sta, 0.5)
        self.assertTrue(bool(mask.any(-1).all()))
        full = mask.repeat_interleave(64, -2).repeat_interleave(64, -1)
        brute = F.scaled_dot_product_attention(q, k, v, attn_mask=full)
        old = nabla.DENSE_ELEMENTS
        try:
            nabla.DENSE_ELEMENTS = 2 * 64 * 4 * 64  # one query block per call
            self.assertLess(float((nabla.dense(q, k, v, mask) - brute).abs().max()), 1e-5)
        finally:
            nabla.DENSE_ELEMENTS = old
        released = nabla_block_mask(q, k, sta, thr=0.5)
        self.assertTrue(torch.equal(released.to_dense().bool(), mask))
        self.assertFalse(bool(mask.all()))  # sparse: some blocks are left out
        theirs = compiled_semantics(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), released).transpose(1, 2)
        self.assertLess(float((nabla.attention(q, k, v, sta, 0.5) - theirs).abs().max()), 1e-5)


class StandInCard(unittest.TestCase):
    """NABLA uses flex attention only on a card Triton compiles for; the tests' stand-in card (capability (0, 0)) takes the dense route."""

    def test_flex_only_on_a_card_triton_compiles_for(self):
        from unittest import mock

        from graft_restore.kandinsky_vsr import nabla

        cuda = torch.device("cuda")
        with mock.patch.object(torch.cuda, "is_available", lambda: False):
            self.assertFalse(nabla.triton_card(cuda))
        with mock.patch.object(torch.cuda, "is_available", lambda: True), \
                mock.patch.object(torch.cuda, "get_device_capability", lambda *_a: (0, 0)):
            self.assertFalse(nabla.triton_card(cuda))
        with mock.patch.object(torch.cuda, "is_available", lambda: True), \
                mock.patch.object(torch.cuda, "get_device_capability", lambda *_a: (8, 9)):
            self.assertTrue(nabla.triton_card(cuda))
        self.assertFalse(nabla.triton_card(torch.device("cpu")))


class Pipeline(unittest.TestCase):
    def test_tiles_and_windows(self):
        from diffusers.pipelines.kandinsky6.pipeline_kandinsky6_sr import _hann_window_2d, _tile_positions

        for length, tile in ((352, 256), (640, 384), (1080, 256), (256, 256), (300, 128)):
            self.assertEqual(pipeline.tile_positions(length, tile, 0.2, 16), _tile_positions(length, tile, 0.2, 16))
        self.assertTrue(torch.equal(pipeline.hann(512, 768), _hann_window_2d(512, 768, torch.device("cpu"))))
        p = pipeline.plan(352, 640, "x2")
        self.assertEqual((p.tile_out, p.tile_in, p.tops, p.lefts), ((512, 768), (256, 384), [0, 96], [0, 256]))
        p = pipeline.plan(100, 90, "x4")  # smaller than a tile: padded to one
        self.assertEqual((p.ph, p.pw, p.tiles, p.out_size), (128, 128, [(0, 0)], (400, 360)))
        self.assertEqual(pipeline.plan(352, 640, "x2.25").out_size, (792, 1440))
        for total, size, over in ((300, 121, 8), (121, 121, 8), (122, 121, 8), (40, 9, 0)):
            spans = pipeline.windows(total, size, over)
            weight = torch.zeros(total)
            for i, (a, b) in enumerate(spans):
                self.assertLessEqual(b - a, size)
                weight[a:b] += pipeline.fade(spans, i)
            self.assertEqual((spans[0][0], spans[-1][1]), (0, total))
            self.assertTrue(bool((weight > 0.99).all()) and bool((weight < 1.01).all()))

    def run_ours(self, dit, vae, up, frames, scale, gen, window=121, overlap=8, cancel=None):
        sched = piflow.schedule(PF)
        p = pipeline.plan(frames.shape[1], frames.shape[2], scale, tile_sizes=TILES)

        def refine(z, index, tick):
            x = z.permute(0, 2, 3, 4, 1)
            n = torch.randn(x.shape, generator=gen)
            x = (1 - 0.7 ** 2) ** 0.5 * x + 0.7 * n
            for i in range(2):
                x = piflow.step(PF, sched, i, dit(x, sched.timestep(i, 1000).expand(1)), x)
                tick()
            return x.permute(0, 4, 1, 2, 3)

        seen = []
        out = pipeline.run(frames, p, window=window, window_overlap=overlap, nfe=2,
                           encode=lambda v: pipeline.encode_tiles(v, p, lambda x: vae.encode(x) * KV.scaling, True),
                           upscale=lambda z, s: up(z, s), refine=refine, decode=lambda z: vae.decode(z / KV.scaling),
                           check=cancel or (lambda: None), progress=lambda d, t: seen.append((d, t)))
        return out, seen

    def test_the_pipeline_equals_diffusers(self):
        from diffusers import Kandinsky6SRPipeline, PiflowScheduler

        dit, vae, up, state = tiny()
        ref_up, _ = reference_upscaler()
        ref = Kandinsky6SRPipeline(transformer=reference_dit(dit.state_dict()), vae=reference_vae(vae.state_dict()),
                                   scheduler=PiflowScheduler(shift=PF.shift, n_grid=PF.n_grid), latent_upscaler=ref_up)
        ref.set_progress_bar_config(disable=True)
        frames = torch.rand(9, 96, 160, 3, generator=torch.Generator().manual_seed(6))
        for scale in ("x2", "x4"):
            gen = torch.Generator().manual_seed(7)
            with released_attention():
                    want = ref(video=frames.numpy(), resolution_scale=int(scale[1:]), num_inference_steps=2, generator=gen, output_type="pt",
                           min_overlap=0.2).frames[0].permute(0, 2, 3, 1)
            with torch.no_grad():
                got, seen = self.run_ours(dit, vae, up, frames, scale, torch.Generator().manual_seed(7))
            self.assertEqual(got.shape, want.shape)
            self.assertLess(float((got - want).abs().max()), 2e-3, scale)
            self.assertEqual(seen[-1][0], seen[-1][1])

    def test_a_long_clip_runs_in_windows_of_padded_frames(self):
        dit, vae, up, _ = tiny()
        frames = torch.rand(14, 64, 64, 3, generator=torch.Generator().manual_seed(8))
        lengths = []
        old = pipeline.prepare

        def prepare(f, p):
            v = old(f, p)
            lengths.append((f.shape[0], v.shape[2]))
            return v

        pipeline.prepare = prepare
        try:
            out, seen = self.run_ours(dit, vae, up, frames, "x2", torch.Generator().manual_seed(9), window=9, overlap=4)
        finally:
            pipeline.prepare = old
        self.assertEqual(out.shape, (14, 128, 128, 3))
        self.assertEqual(lengths, [(9, 9), (9, 9)])  # 0..9 and 5..14
        self.assertTrue(bool(torch.isfinite(out).all()))
        out, _ = self.run_ours(dit, vae, up, frames[:10], "x2", torch.Generator().manual_seed(9))
        self.assertEqual(out.shape[0], 10)  # padded to 13 inside, cut back

    def test_cancel_stops_between_steps(self):
        dit, vae, up, _ = tiny()
        calls = []

        def cancel():
            calls.append(1)
            if len(calls) > 2:
                raise g.Cancelled()

        with self.assertRaises(g.Cancelled):
            self.run_ours(dit, vae, up, torch.rand(5, 64, 64, 3), "x2", torch.Generator().manual_seed(0), cancel=cancel)


def write_bundle(root: Path, dit: SRTransformer, up_state: dict, vae: KVAE | None, *, distilled: bool = True) -> Path:
    (root / "transformer").mkdir(parents=True, exist_ok=True)
    (root / "latent_upscaler").mkdir(exist_ok=True)
    (root / "scheduler").mkdir(exist_ok=True)
    (root / "model_index.json").write_text(json.dumps({"_class_name": "Kandinsky6SRPipeline"}))
    (root / "scheduler" / "scheduler_config.json").write_text(json.dumps({"_class_name": "PiflowScheduler", "n_grid": PF.n_grid, "nfe": 2,
                                                                            "shift": 5.0}))
    (root / "transformer" / "config.json").write_text(json.dumps({"axes_dims": list(DIT.axes_dims), "patch_size": [1, 1, 1],
                                                                  "attention_params": {"512": {"P": DIT.threshold, "wT": 3, "wH": 3, "wW": 3}}}))
    state = {k: v.contiguous() for k, v in dit.state_dict().items()}
    if not distilled:
        state["out_layer.out_layer.weight"] = state["out_layer.out_layer.weight"][:DIT.in_dim].contiguous()
        state["out_layer.out_layer.bias"] = state["out_layer.out_layer.bias"][:DIT.in_dim].contiguous()
    save_file(state, str(root / "transformer" / "diffusion_pytorch_model.safetensors"))
    save_file({k: v.contiguous() for k, v in up_state.items()}, str(root / "latent_upscaler" / "diffusion_pytorch_model.safetensors"))
    if vae is not None:
        (root / "vae").mkdir(exist_ok=True)
        (root / "vae" / "config.json").write_text(json.dumps({"scaling_factor": 0.5}))
        save_file({k: v.contiguous() for k, v in vae.state_dict().items()}, str(root / "vae" / "diffusion_pytorch_model.safetensors"))
    return root


class Loading(unittest.TestCase):
    def test_a_bundle_and_a_vae_folder_load(self):
        dit, vae, up, state = tiny()
        with tempfile.TemporaryDirectory() as tmp:
            root = write_bundle(Path(tmp) / "bundle", dit, state, None)
            vroot = Path(tmp) / "kvae"
            write_bundle(Path(tmp) / "full", dit, state, vae)
            write_bundle(Path(tmp) / "other", dit, state, vae)
            (Path(tmp) / "other" / "vae").rename(vroot)
            found = loaders.describe(root, vroot, "fp32")
            self.assertEqual(C.DiTConfig.from_json(found["model"]["config"]), C.DiTConfig(**{**DIT.to_json(), "window": (3, 3, 3)}))
            self.assertEqual(C.UpscalerConfig.from_json(found["upscaler"]["config"]).scales, (2, 4))
            self.assertEqual(found["vae"]["config"]["scaling"], 0.5)
            net = loaders.load_dit(found["model"])
            self.assertEqual(net.pooled_bias.dtype, torch.float32)
            self.assertTrue(torch.isfinite(net(torch.randn(1, 1, 8, 8, DIT.in_dim), torch.tensor([500.0]))).all())
            bank = loaders.load_upscaler(found["upscaler"])
            self.assertEqual(sum(p.numel() for p in bank.parameters()), sum(p.numel() for p in up.parameters()))
            self.assertIsInstance(loaders.load_vae(found["vae"]), KVAE)
            for dt, want in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
                d = loaders.describe(root, vroot, dt)["model"]
                m = loaders.load_dit(d)
                self.assertEqual((m.visual_embeddings.in_layer.weight.dtype, m.visual_transformer_blocks[0].visual_modulation.out_layer.weight.dtype,
                                  m.time_embeddings.timestep_embedder.linear_1.weight.dtype), (want, torch.float32, torch.float32))
            self.assertEqual(loaders.describe(Path(tmp) / "full", None, "fp32")["vae"]["path"],
                             str(Path(tmp) / "full" / "vae" / "diffusion_pytorch_model.safetensors"))

    def test_other_folders_are_refused_with_a_reason(self):
        dit, vae, up, state = tiny()
        with tempfile.TemporaryDirectory() as tmp:
            root = write_bundle(Path(tmp) / "b", dit, state, None)
            with self.assertRaisesRegex(g.ModelLoadError, "no vae/ folder"):
                loaders.describe(root, None, "fp32")
            with self.assertRaisesRegex(g.ModelLoadError, "has no transformer"):
                loaders.describe(Path(tmp), None, "fp32")
            plain = write_bundle(Path(tmp) / "plain", dit, state, vae, distilled=False)
            with self.assertRaisesRegex(g.ModelLoadError, "not a pi-Flow distilled"):
                loaders.describe(plain, None, "fp32")
            with self.assertRaisesRegex(g.ModelLoadError, "not the Kandinsky 6 video KVAE"):
                loaders.describe(root, root / "transformer", "fp32")


class Node(unittest.TestCase):
    def test_the_node_keeps_the_sound_and_the_frame_rate(self):
        dit, vae, up, state = tiny()
        with tempfile.TemporaryDirectory() as tmp:
            root = write_bundle(Path(tmp) / "b", dit, state, vae)
            found = loaders.describe(root, None, "fp32")
        handles = {k: g.ModelHandle(descriptor=d, key=d["key"], arch=d["arch"]) for k, d in found.items()}
        modules = {"model": dit, "upscaler": up, "vae": vae}
        entries = {d["key"]: SimpleNamespace(module=modules[k]) for k, d in found.items()}
        progress = []
        ctx = SimpleNamespace(
            models=SimpleNamespace(materialize=lambda h: entries[h.key], use=contextmanager(lambda *e, **kw: (yield))),
            noise=lambda seed, shape: torch.randn(shape, generator=torch.Generator().manual_seed(seed)), check_cancelled=lambda: None,
            progress=lambda d, t, a="": progress.append((d, t)), log=SimpleNamespace(info=lambda *a: None, warning=lambda *a: None),
            oom_retry=False, warn=lambda *a, **k: None)
        audio = g.AudioValue(torch.zeros(1, 2, 4000), 16000)
        clip = g.VideoValue(frames=(torch.rand(7, 48, 80, 3) * 255).to(torch.uint8), fps=12.0, audio=audio, fps_num=12, fps_den=1)
        fn = getattr(nodes.kandinsky_vsr_upscale_video, "__wrapped__", nodes.kandinsky_vsr_upscale_video)
        out = fn(ctx, **handles, video=clip, scale="x2", seed=1, tile="auto", overlap=0.2, window=121, window_overlap=8)["video"]
        self.assertEqual(tuple(out.frames.shape), (7, 96, 160, 3))
        self.assertIs(out.audio, audio)
        self.assertEqual((out.fps, out.fps_num, out.fps_den), (12.0, 12, 1))
        self.assertEqual(progress[-1][0], progress[-1][1])


if __name__ == "__main__":
    unittest.main()
