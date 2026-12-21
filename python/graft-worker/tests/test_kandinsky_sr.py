"""Kandinsky ImageSR 2.0 and Flash on tiny random weights: the network against the release's own blocks (diffusers' Kandinsky 5
modules, composed as kandinsky_image_sr.baked_transformer does), the neighbourhood attention's border rule, the creativity
tables, the tiling and the VAE patches, and the bundle folders the loader takes or refuses.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PLUGINS = Path(__file__).parents[2] / "plugins"
sys.path[:0] = [str(PLUGINS / "graft-core-nodes" / "src"), str(PLUGINS / "graft-restore" / "src")]

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

import graft as g
from graft_restore.kandinsky_sr import config as C, loaders, neighborhood as na, pipeline
from graft_restore.kandinsky_sr.network import KandinskySR

AXES = (4, 6, 6)  # head size 16


def tiny_config(flash: bool, blocks: int = 3) -> C.SRConfig:
    blocks = C.FLASH_BLOCKS if flash else blocks
    heads = [1 + i % 2 for i in range(blocks)] if flash else [2] * blocks
    ff = [24 + 8 * (i % 3) for i in range(blocks)] if flash else [64] * blocks
    return C.SRConfig(dim=32, time_dim=16, heads=heads, ff=ff, axes_dims=AXES, flash=flash)


def tiny_state(cfg: C.SRConfig, seed: int = 0) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for k, v in KandinskySR(cfg, torch.float32).state_dict().items():
        r = torch.randn(v.shape, generator=gen) * (0.3 if "table" in k else 0.15)
        out[k] = 1 + 0.1 * r if k.endswith("_norm.weight") else r
    return out


def reference(cfg: C.SRConfig, state: dict[str, torch.Tensor], latent: torch.Tensor, row: int) -> torch.Tensor:
    """The release's baked transformer (regular path) from diffusers' Kandinsky 5 modules; Flash's packed q/k/v are split and
    its bridge is added after block 35, as kandinsky_image_sr.fast.predict does."""
    from diffusers.models.transformers.transformer_kandinsky import (Kandinsky5Attention, Kandinsky5FeedForward, Kandinsky5OutLayer,
                                                                    Kandinsky5RoPE3D, Kandinsky5VisualEmbeddings, fractal_flatten,
                                                                    fractal_unflatten)

    head = sum(cfg.axes_dims)
    embed = Kandinsky5VisualEmbeddings(16, cfg.dim, (1, 2, 2))
    embed.in_layer.load_state_dict({"weight": state["visual_embeddings.in_layer.weight"], "bias": state["visual_embeddings.in_layer.bias"]})
    rope3d = Kandinsky5RoPE3D(cfg.axes_dims)
    out_layer = Kandinsky5OutLayer(cfg.dim, cfg.time_dim, 16, (1, 2, 2))
    out_layer.load_state_dict({k[len("out_layer."):]: v for k, v in state.items() if k.startswith("out_layer.")})
    hidden = latent.permute(0, 2, 3, 1).unsqueeze(1)
    x = embed(hidden)
    shape = x.shape[:-1]
    _, _, h, w = shape
    pos = (torch.arange(1), torch.arange(h), torch.arange(w))
    rope = rope3d(shape, pos, (1.0, 1.0, 1.0))
    x, rope = fractal_flatten(x, rope, shape, block_mask=False)
    for i in range(cfg.blocks):
        p = f"visual_transformer_blocks.{i}."
        inner = cfg.heads[i] * head
        attn = Kandinsky5Attention(inner, head)
        attn.out_layer = torch.nn.Linear(inner, cfg.dim)
        attn.to_query, attn.to_key, attn.to_value = (torch.nn.Linear(cfg.dim, inner) for _ in range(3))
        if cfg.flash:
            qw, kw, vw = state[p + "self_attention.qkv.weight"].chunk(3)
            qb, kb, vb = state[p + "self_attention.qkv.bias"].chunk(3)
            parts = {"to_query.weight": qw, "to_query.bias": qb, "to_key.weight": kw, "to_key.bias": kb, "to_value.weight": vw,
                     "to_value.bias": vb}
        else:
            parts = {f"{n}.{t}": state[f"{p}self_attention.{n}.{t}"] for n in ("to_query", "to_key", "to_value") for t in ("weight", "bias")}
        parts |= {f"{n}.{t}": state[f"{p}self_attention.{n}.{t}"] for n, t in (("out_layer", "weight"), ("out_layer", "bias"),
                                                                                ("query_norm", "weight"), ("key_norm", "weight"))}
        attn.load_state_dict(parts)
        ff = Kandinsky5FeedForward(cfg.dim, cfg.ff[i])
        ff.load_state_dict({"in_layer.weight": state[p + "feed_forward.in_layer.weight"], "out_layer.weight": state[p + "feed_forward.out_layer.weight"]})
        if cfg.flash and i == C.BRIDGE_AT:
            x = x + x @ state["bridge.weight"].T + state["bridge_bias"]
        a, f = state[p + "visual_modulation_table"][row][None, None].chunk(2, dim=-1)
        shift, scale, gate = a.chunk(3, dim=-1)
        y = F.layer_norm(x, (cfg.dim,)) * (scale + 1.0) + shift
        x = x + gate * attn(y, rotary_emb=rope, sparse_params=None)
        x = x + state[p + "xattn_bias_table"][row][None, None]
        shift, scale, gate = f.chunk(3, dim=-1)
        x = x + gate * ff(F.layer_norm(x, (cfg.dim,)) * (scale + 1.0) + shift)
    x = fractal_unflatten(x, shape, block_mask=False)
    out = out_layer(x, None, state["time_embed_table"][row][None])
    return out.squeeze(1).permute(0, 3, 1, 2)


def brute_neighborhood(q, k, v, window):
    """NATTEN's na2d by definition: every query's window, shifted inwards at the borders."""
    _, h, w, heads, d = q.shape
    rows, cols = na.starts(h, window), na.starts(w, window)
    i = torch.arange(h)[:, None].expand(h, w).flatten()
    j = torch.arange(w)[None, :].expand(h, w).flatten()
    dr = i[None, :] - rows[i][:, None]
    dc = j[None, :] - cols[j][:, None]
    mask = (dr >= 0) & (dr < window) & (dc >= 0) & (dc < window)
    flat = [t.reshape(1, h * w, heads, d).transpose(1, 2) for t in (q, k, v)]
    y = F.scaled_dot_product_attention(*flat, attn_mask=mask)
    return y.transpose(1, 2).reshape(q.shape)


class Network(unittest.TestCase):
    def check(self, flash: bool, size: tuple[int, int]) -> None:
        cfg = tiny_config(flash)
        state = tiny_state(cfg, seed=3 if flash else 2)
        model = KandinskySR(cfg, torch.float32)
        model.load_state_dict(state)
        latent = torch.randn(1, 16, *size, generator=torch.Generator().manual_seed(5))
        with torch.no_grad():
            want = reference(cfg, state, latent, row=7)
        got = model(latent, 7)
        self.assertEqual(got.shape, latent.shape)
        # The release rounds the rotated queries and keys to bf16 even in fp32 (Kandinsky5AttnProcessor); nothing else differs.
        self.assertLess(float((got - want).abs().max() / want.abs().max()), 2e-3)

    def test_2_0_is_the_release_network(self):
        self.check(False, (12, 20))

    def test_flash_is_the_release_network_where_the_window_covers_the_picture(self):
        """A 7 x 7 token grid: the 7 x 7 neighbourhood is the whole picture, so the release's full-attention blocks are the reference."""
        self.check(True, (14, 14))

    def test_flash_attends_locally(self):
        cfg = tiny_config(True)
        model = KandinskySR(cfg, torch.float32)
        model.load_state_dict(tiny_state(cfg, 4))
        latent = torch.randn(1, 16, 80, 80, generator=torch.Generator().manual_seed(6))
        moved = latent.clone()
        moved[..., -8:, -8:] += 1.0  # far corner: more than 31 tokens from the first one
        a, b = model(latent, 0), model(moved, 0)
        # Information travels at most 15 tokens per block, so after 47 blocks it reaches every token: only check that it changes
        # and that the output stays finite.
        self.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all())
        self.assertGreater(float((a - b).abs().max()), 0)


class Neighborhood(unittest.TestCase):
    def test_the_border_rule_of_natten(self):
        gen = torch.Generator().manual_seed(1)
        for (h, w, window) in ((13, 19, 5), (9, 9, 7), (40, 37, 31)):
            q, k, v = (torch.randn(1, h, w, 2, 8, generator=gen) for _ in range(3))
            want = brute_neighborhood(q, k, v, window)
            self.assertLess(float((na.blocked(q, k, v, window) - want).abs().max()), 1e-5)

    def test_flex_attention_follows_the_same_rule(self):
        """The plan's block mask on CPU (eager flex attention): the token order and the mask give the same result."""
        gen = torch.Generator().manual_seed(2)
        h, w, window = 20, 27, 7
        q, k, v = (torch.randn(1, h, w, 2, 16, generator=gen) for _ in range(3))
        try:
            from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        except ImportError:
            self.skipTest("no flex attention in this PyTorch")
        order = na.tile_order(h, w)
        self.assertEqual(sorted(order.tolist()), list(range(h * w)))
        rows, cols = order // w, order % w
        fr, fc = na.starts(h, window)[rows], na.starts(w, window)[cols]

        def mask_mod(b, head, qi, ki):
            dr, dc = rows[ki] - fr[qi], cols[ki] - fc[qi]
            return (dr >= 0) & (dr < window) & (dc >= 0) & (dc < window)

        mask = create_block_mask(mask_mod, None, None, h * w, h * w, device="cpu")
        tokens = [t.reshape(1, h * w, 2, 16)[:, order].transpose(1, 2) for t in (q, k, v)]
        y = flex_attention(*tokens, block_mask=mask).transpose(1, 2)
        out = torch.empty(1, h * w, 2, 16)
        out[:, order] = y
        self.assertLess(float((out.reshape(q.shape) - brute_neighborhood(q, k, v, window)).abs().max()), 1e-5)

    def test_no_plan_without_a_card(self):
        self.assertIsNone(na.plan(8, 8, 7, torch.device("cpu")))

    def test_flex_attention_always_takes_the_same_number_of_heads(self):
        """Flash's blocks have nine head counts; each new shape would compile flex attention again, and past PyTorch's recompile
        limit it runs eagerly with the whole score matrix in memory (16 GB more for a 3072 x 2048 picture)."""
        seen = []

        def fake(q, k, v, block_mask=None):
            seen.append(q.shape[1])
            return q

        plan = na.Plan.__new__(na.Plan)
        plan.h, plan.w, plan.window, plan.group, plan.mask = 4, 6, 3, 2, None
        plan.order = na.tile_order(4, 6)
        q = torch.randn(1, 4, 6, 20, 8)
        old = na._flex["fn"]
        na._flex["fn"] = fake
        try:
            for heads in (20, 12, 2, 6):
                out = plan(q[..., :heads, :], q[..., :heads, :], q[..., :heads, :])
                self.assertTrue(torch.equal(out, q[..., :heads, :]))
        finally:
            na._flex["fn"] = old
        self.assertEqual(set(seen), {2})


class StandInCard(unittest.TestCase):
    """The tests' stand-in card (capability (0, 0)) and a machine without a card take the blocked fallback: compiling flex attention
    for the processor took the CI machine's memory."""

    def test_no_flex_plan_without_a_card_triton_compiles_for(self):
        from unittest import mock

        cuda = torch.device("cuda")
        with mock.patch.object(torch, "compile") as compile_:
            with mock.patch.object(torch.cuda, "is_available", lambda: False):
                self.assertIsNone(na.plan(4, 4, 3, cuda))
            with mock.patch.object(torch.cuda, "is_available", lambda: True), \
                    mock.patch.object(torch.cuda, "get_device_capability", lambda *_a: (0, 0)):
                self.assertIsNone(na.plan(4, 4, 3, cuda))
            compile_.assert_not_called()
        self.assertFalse(na.triton_card(torch.device("cpu")))


class Tables(unittest.TestCase):
    def test_creativity_picks_the_release_timestep(self):
        cfg = tiny_config(False)
        self.assertEqual(C.timestep(cfg, 4, 4), (0.244, C.BAKED_TIMESTEPS.index(0.244)))
        self.assertEqual(C.timestep(cfg, 2, 4)[0], 0.15)
        self.assertEqual(C.timestep(cfg, 1, 4)[0], 0.05)
        self.assertEqual(C.timestep(cfg, 1, 8)[0], 0.118)
        cfg.x1_legacy = True  # a bundle that records the first x1 default (0.025)
        self.assertEqual(C.timestep(cfg, 1, 4)[0], 0.025)
        self.assertEqual(C.timestep(cfg, 1, 8)[0], 0.10)
        for scale in C.SCALES:
            for level in range(9):
                t, row = C.timestep(cfg, scale, level)
                self.assertAlmostEqual(C.BAKED_TIMESTEPS[row], t)
        with self.assertRaises(ValueError):
            C.timestep(cfg, 3, 4)
        with self.assertRaises(ValueError):
            C.timestep(cfg, 4, 9)


def _encode(px: torch.Tensor) -> torch.Tensor:
    return F.avg_pool2d(px, 8).repeat(1, 6, 1, 1)[:, :16]


def _decode(z: torch.Tensor) -> torch.Tensor:
    return F.interpolate(z[:, :3], scale_factor=8, mode="nearest")


class Tiling(unittest.TestCase):
    def test_tiles_cover_the_picture_and_blend_to_one(self):
        gen = torch.Generator().manual_seed(3)
        image = torch.rand(1, 3, 300, 340, generator=gen)
        identity = lambda z: z  # noqa: E731
        zero = lambda z: torch.zeros_like(z)  # noqa: E731
        out = pipeline.tiled(zero, identity, identity, image, 4, 0.244, 0.25)
        self.assertEqual(out.shape, (1, 3, 1200, 1360))
        whole = F.interpolate(image, scale_factor=4, mode="bicubic", align_corners=False).clamp(0, 1)
        self.assertLess(float((out - whole)[..., 8:-8, 8:-8].abs().mean()), 2e-3)
        flat = pipeline.tiled(zero, identity, identity, torch.full((1, 3, 300, 340), 0.3), 2, 0.15, 0.25)
        self.assertLess(float((flat - 0.3).abs().max()), 1e-5)

    def test_a_small_picture_is_padded_to_one_tile(self):
        out = pipeline.tiled(lambda z: torch.zeros_like(z), lambda z: z, lambda z: z, torch.rand(1, 3, 100, 60), 4, 0.244, 0.25)
        self.assertEqual(out.shape, (1, 3, 400, 240))

    def test_vae_patches_equal_one_pass(self):
        image = torch.rand(1, 3, 1104, 752, generator=torch.Generator().manual_seed(4))
        whole = _encode(image)
        self.assertLess(float((pipeline.vae_pass(_encode, image, 512, 0.25, True) - whole).abs().max()), 1e-5)
        back = pipeline.vae_pass(_decode, whole, 512, 0.25, False)
        self.assertLess(float((back - _decode(whole)).abs().max()), 1e-5)
        ys, length = pipeline.vae_grid(1104, 512, 0.25)
        self.assertEqual(length % 16, 0)
        self.assertEqual(ys[0], 0)
        self.assertEqual(ys[-1] + length, 1104)

    def test_flash_keeps_the_size_and_the_colours(self):
        image = torch.rand(1, 3, 40, 52, generator=torch.Generator().manual_seed(5))
        calls = []

        def predict(z):
            calls.append(tuple(z.shape))
            return torch.zeros_like(z)

        out = pipeline.flash(predict, _encode, _decode, image, 2, 0.15, 1024, 0.25)
        self.assertEqual(out.shape, (1, 3, 80, 104))
        self.assertEqual(calls, [(1, 16, 62, 62)])  # padded to 496 px: 31 tokens a side
        ref = pipeline.upscale(image, 2)
        blur = lambda t: F.avg_pool2d(t, 16)  # noqa: E731
        self.assertLess(float((blur(out) - blur(ref)).abs().max()), 0.05)

    def test_wavelet_of_the_same_picture_is_the_picture(self):
        image = torch.rand(1, 3, 64, 48, generator=torch.Generator().manual_seed(6))
        self.assertLess(float((pipeline.wavelet(image.clone(), image) - image).abs().max()), 1e-6)


def write_bundle(root: Path, cfg: C.SRConfig, state: dict[str, torch.Tensor], *, x1: float = 0.05) -> Path:
    (root / "transformer").mkdir(parents=True, exist_ok=True)
    (root / "model_index.json").write_text(json.dumps({"_class_name": "KandinskyImageSRPipeline", "one_step_t_by_factor": {"1": x1, "2": 0.15, "4": 0.244}}))
    tcfg = {"axes_dims": list(cfg.axes_dims), "baked_timesteps": list(cfg.timesteps), "num_visual_blocks": cfg.blocks}
    if cfg.flash:
        tcfg["flash_layout"] = [[h, f] for h, f in zip(cfg.heads, cfg.ff)]
    (root / "transformer" / "config.json").write_text(json.dumps(tcfg))
    save_file({k: v.to(torch.bfloat16) for k, v in state.items()}, str(root / "transformer" / "diffusion_pytorch_model.safetensors"))
    return root


class Loading(unittest.TestCase):
    def test_both_bundles_load_and_are_told_apart(self):
        with tempfile.TemporaryDirectory() as tmp:
            for flash in (False, True):
                cfg = tiny_config(flash)
                folder = write_bundle(Path(tmp) / f"b{flash}", cfg, tiny_state(cfg))
                d = loaders.describe(folder, "fp32")
                self.assertEqual(d["variant"], "2.0 Flash" if flash else "2.0")
                got = C.SRConfig.from_json(d["config"])
                self.assertEqual((got.heads, got.ff, got.axes_dims, got.flash), (cfg.heads, cfg.ff, cfg.axes_dims, flash))
                module = loaders.load(d)
                self.assertEqual(module.time_embed_table.dtype, torch.float32)
                self.assertTrue(torch.isfinite(module(torch.randn(1, 16, 8, 8), 3)).all())
                self.assertEqual(loaders.describe(folder / "transformer", "fp32")["config"], d["config"])

    def test_the_x1_table_follows_the_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = tiny_config(False)
            self.assertFalse(loaders.describe(write_bundle(Path(tmp) / "a", cfg, tiny_state(cfg)), "fp32")["config"]["x1_legacy"])
            self.assertTrue(loaders.describe(write_bundle(Path(tmp) / "b", cfg, tiny_state(cfg), x1=0.025), "fp32")["config"]["x1_legacy"])

    def test_other_layouts_are_refused_with_a_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = tiny_config(False)
            state = {k: v for k, v in tiny_state(cfg).items() if "visual_modulation_table" not in k}
            folder = write_bundle(Path(tmp) / "unbaked", cfg, state)
            with self.assertRaisesRegex(g.ModelLoadError, "baked table"):
                loaders.describe(folder, "fp32")
            with self.assertRaisesRegex(g.ModelLoadError, "has no transformer"):
                loaders.describe(Path(tmp), "fp32")
            cfg = tiny_config(True)
            state = {k: v for k, v in tiny_state(cfg).items() if not k.startswith("visual_transformer_blocks.46.")}
            with self.assertRaisesRegex(g.ModelLoadError, "47 blocks"):
                loaders.describe(write_bundle(Path(tmp) / "short", cfg, state), "fp32")


if __name__ == "__main__":
    unittest.main()
