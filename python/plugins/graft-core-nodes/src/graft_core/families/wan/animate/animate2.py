"""Wan 2.2 Animate-2 14B: diffusers `models/transformers/transformer_wan_animate_2.py` (WanAnimate2Transformer3DModel,
Apache-2.0) on the release file's own names (`blocks.N.block.*`), with the Wan network of `families/wan/network.py`.

Animate-2 takes its motion from the driving video itself, in context: a reference pass runs the driving segment's
latents (with an all-ones I2V mask) through every block at model time 1, under a reference prompt and the CLIP tokens of
the driving clip's first frame, and keeps each layer's self-attention keys (rotated on a grid shifted one frame later
and one grid width to the right) and values. Every denoising call then lets the tokens of generated frame f attend to
all generated tokens plus the reference tokens of driving latent frame f - 1 (diffusers' flex BlockMask, here one
attention call per frame, so no mask is materialised). The unconditional branch skips block 9.

The per-entry inputs come from `extras["wan_animate2"]` (`driving` [1, 36, T, h, w], `context` the reference prompt's
umT5 tokens, `clip` the driving frame's CLIP tokens, `uncond`); the reference keys and values are computed once per
driving segment and shared by both prompts.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention
from graft_core.families.wan import config as C
from graft_core.families.wan.network import (POST, PRE, WanBlock, WanConfig, WanModel, _dtype_for, _layer_norm, _lin, _lin32,
                                             apply_rope, config_from, sinusoidal, unpatchify)
from graft_core.patches import PatchContext, point

KEY = "wan_animate2"
UNCOND_SKIP = 9  # the block the unconditional branch skips
REFER_OFFSET = (1, 0, -1)  # (t, h, w) RoPE offsets of the reference; -1: the reference grid's size on that axis
REF_TIME = 1.0  # model time of the reference pass


def file_names(header: dict[str, Any]) -> dict[str, Any]:
    """`blocks.N.block.X` -> `blocks.N.X` (the Wan network's names, for its config)."""
    out = {}
    for k, v in header.items():
        parts = k.split(".")
        if len(parts) > 3 and parts[0] == "blocks" and parts[2] == "block":
            k = ".".join(parts[:2] + parts[3:])
        out[k] = v
    return out


def animate2_config_from(header: dict[str, Any]) -> WanConfig:
    return config_from(file_names(header))


def rope_offset(head_dim: int, grid: tuple[int, int, int], offsets: tuple[int, int, int], device: torch.device,
                theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    f, h, w = grid
    parts = (head_dim - 4 * (head_dim // 6), 2 * (head_dim // 6), 2 * (head_dim // 6))
    angles = []
    for size, n, off, view in zip(parts, (f, h, w), offsets, ((f, 1, 1), (1, h, 1), (1, 1, w))):
        inv = 1.0 / torch.pow(theta, torch.arange(0, size, 2, device=device, dtype=torch.float64) / size)
        a = torch.outer(torch.arange(n, device=device, dtype=torch.float64) + off, inv)
        angles.append(a.view(*view, -1).expand(f, h, w, -1))
    ang = torch.cat(angles, dim=-1).reshape(f * h * w, head_dim // 2)
    return torch.cos(ang).float(), torch.sin(ang).float()


class Wrapped(nn.Module):
    """A Wan block (`block`, the file's name) whose self-attention the caller computes: `self_attn(module, x)`."""

    def __init__(self, cfg: WanConfig):
        super().__init__()
        self.block = WanBlock(cfg)

    def forward(self, x: torch.Tensor, e0: torch.Tensor, ctx: torch.Tensor, img_len: int, dt: torch.dtype, self_attn: Any) -> torch.Tensor:
        block = self.block
        e = list((block.modulation.float() + e0).chunk(6, dim=1))
        y = self_attn(block.self_attn, (_layer_norm(x, block.eps) * (1 + e[1]) + e[0]).to(dt))
        x = x + y.float() * e[2]
        cross_in = _layer_norm(x, block.eps, block.norm3) if isinstance(block.norm3, nn.LayerNorm) else x
        x = x + block.cross_attn(cross_in.to(dt), ctx, img_len, dt).float()
        h = block.ffn[1](_lin(block.ffn[0], (_layer_norm(x, block.eps) * (1 + e[4]) + e[3]).to(dt), dt))
        return x + _lin(block.ffn[2], h, dt).float() * e[5]


def _qkv(attn: nn.Module, x: torch.Tensor, dt: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q = attn.norm_q(_lin(attn.q, x, dt)).to(dt).unflatten(-1, (attn.heads, -1))
    k = attn.norm_k(_lin(attn.k, x, dt)).to(dt).unflatten(-1, (attn.heads, -1))
    v = _lin(attn.v, x, dt).to(dt).unflatten(-1, (attn.heads, -1))
    return q, k, v


class WanAnimate2Model(WanModel):
    reads = (KEY,)

    def __init__(self, cfg: WanConfig):
        super().__init__(cfg)
        self.blocks = nn.ModuleList([Wrapped(cfg) for _ in range(cfg.num_layers)])
        self._kv: dict[tuple, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self.kv_device: str | None = None  # None: the compute device; "cpu" keeps the reference keys / values in RAM

    # -- shared embedding ----------------------------------------------------------------------------------------------
    def _time(self, t: torch.Tensor, b: int, dev: torch.device) -> torch.Tensor:
        cfg, dt = self.config, self.compute_dtype
        tt = torch.as_tensor(t, device=dev).float().reshape(-1)
        emb = sinusoidal(cfg.freq_dim, tt.expand(b) if tt.numel() == 1 else tt)
        e = _lin32(self.time_embedding[2], F.silu(_lin32(self.time_embedding[0], emb, dt)), dt)
        return e

    def _context(self, context: torch.Tensor, clip: torch.Tensor | None, b: int) -> tuple[torch.Tensor, int]:
        dt = self.compute_dtype
        if context.shape[1] < C.TEXT_LEN:
            context = F.pad(context, (0, 0, 0, C.TEXT_LEN - context.shape[1]))
        ctx = _lin(self.text_embedding[2], self.text_embedding[1](_lin(self.text_embedding[0], context, dt)).to(dt), dt)
        img_len = 0
        if clip is not None and hasattr(self, "img_emb"):
            img = self.img_emb(clip, dt).to(ctx.dtype)
            img = img.expand(b, -1, -1) if img.shape[0] == 1 and b > 1 else img
            img_len = img.shape[1]
            ctx = torch.cat([img, ctx], dim=1)
        return ctx.to(dt), img_len

    def _tokens(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        pe = self.patch_embedding
        tokens = pe(x.to(_dtype_for(pe, self.compute_dtype)))
        grid = tuple(int(n) for n in tokens.shape[2:])
        return tokens.flatten(2).transpose(1, 2).float(), grid

    # -- reference pass ------------------------------------------------------------------------------------------------
    def reference(self, driving: torch.Tensor, context: torch.Tensor, clip: torch.Tensor | None) -> dict[str, Any]:
        """Run the reference pass: per layer the rotated keys and the values of the driving tokens."""
        dt, cfg = self.compute_dtype, self.config
        dev = self.patch_embedding.weight.device
        tokens, grid = self._tokens(driving.to(dev))
        offsets = tuple(o if o >= 0 else grid[a] for a, o in enumerate(REFER_OFFSET))
        freqs = rope_offset(cfg.dim // cfg.num_heads, grid, offsets, dev)
        e = self._time(torch.tensor([REF_TIME]), 1, dev)
        e0 = _lin32(self.time_projection[1], F.silu(e), dt).unflatten(1, (6, cfg.dim))
        ctx, img_len = self._context(context.to(dev), None if clip is None else clip.to(dev), 1)
        store = torch.device(self.kv_device) if self.kv_device else dev
        layers: list[tuple[torch.Tensor, torch.Tensor]] = []

        def extract(attn: nn.Module, x: torch.Tensor) -> torch.Tensor:
            q, k, v = _qkv(attn, x, dt)
            q, k = apply_rope(q, freqs), apply_rope(k, freqs)
            layers.append((k.to(store), v.to(store)))
            return _lin(attn.o, attention(q, k, v, layout="bshd").flatten(2), dt)

        for wrapped in self.blocks:
            tokens = wrapped(tokens, e0, ctx, img_len, dt, extract)
        return {"grid": grid, "layers": layers}

    def reference_for(self, info: dict[str, Any]) -> dict[str, Any]:
        drv, ctx = info["driving"], info["context"]

        def probe(t: torch.Tensor) -> tuple:
            p = t.reshape(-1)[:: max(1, t.numel() // 4096)].double()
            return id(t), tuple(t.shape), float(p.sum()), float((p * p).sum())

        key = (probe(drv), probe(ctx), None if info.get("clip") is None else probe(info["clip"]), str(self.compute_dtype))
        hit = self._kv.get(key)
        if hit is None:
            self._kv.clear()
            hit = self._kv[key] = self.reference(drv, ctx, info.get("clip"))
        return hit

    # -- denoising call ------------------------------------------------------------------------------------------------
    def _generate(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor, clip: torch.Tensor | None, ref: dict[str, Any],
                  uncond: bool, pctx: PatchContext) -> torch.Tensor:
        cfg, dt = self.config, self.compute_dtype
        b = x.shape[0]
        tokens, grid = self._tokens(x)
        freqs = self.freqs(grid, tokens.device)
        e = self._time(t, b, tokens.device)
        e0 = _lin32(self.time_projection[1], F.silu(e), dt).unflatten(1, (6, cfg.dim))
        ctx, img_len = self._context(context, clip, b)
        frames, hw = grid[0], grid[1] * grid[2]
        rframes, rh, rw = ref["grid"]
        rhw = rh * rw
        pctx.extras.update(e0=e0, context=ctx, context_img_len=img_len, freqs=freqs, grid=grid, seq_len=frames * hw)
        tokens = point(PRE, tokens, pctx)

        for i, wrapped in enumerate(self.blocks):
            if uncond and i == UNCOND_SKIP:
                continue
            kr, vr = ref["layers"][i]

            def cached(attn: nn.Module, h: torch.Tensor, kr: torch.Tensor = kr, vr: torch.Tensor = vr) -> torch.Tensor:
                q, k, v = _qkv(attn, h, dt)
                q, k = apply_rope(q, freqs), apply_rope(k, freqs)
                krd, vrd = kr.to(q.device, q.dtype), vr.to(q.device, q.dtype)
                out = []
                for f in range(frames):
                    qf = q[:, f * hw:(f + 1) * hw]
                    r = f - 1
                    if 0 <= r < rframes:
                        kk = torch.cat([k, krd[:, r * rhw:(r + 1) * rhw].expand(b, -1, -1, -1)], dim=1)
                        vv = torch.cat([v, vrd[:, r * rhw:(r + 1) * rhw].expand(b, -1, -1, -1)], dim=1)
                    else:
                        kk, vv = k, v
                    out.append(attention(qf, kk, vv, layout="bshd"))
                return _lin(attn.o, torch.cat(out, dim=1).flatten(2), dt)

            tokens = wrapped(tokens, e0, ctx, img_len, dt, cached)
        tokens = point(POST, tokens, pctx)
        return unpatchify(self.head(tokens, e, dt), grid, cfg.patch, cfg.out_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor, clip: torch.Tensor | None = None, *,
                patch_ctx: PatchContext | None = None, animate2: list[dict[str, Any]] | None = None, **_unused: Any) -> torch.Tensor:
        """`animate2`: one inputs dict per batch group (default: the patch context's entries, in row order)."""
        pctx = patch_ctx or PatchContext()
        if animate2 is None:
            entries = getattr(pctx, "entries", None) or []
            infos = [(e.extras or {}).get(KEY) for e in entries]
            if not entries or any(i is None for i in infos):
                raise ValueError("Wan Animate-2 needs its driving-video inputs on both prompts (Wan Animate-2 to video)")
            animate2 = infos
        per = x.shape[0] // len(animate2)
        tt = torch.as_tensor(t, device=x.device).float().reshape(-1)
        outs = []
        for g_i, info in enumerate(animate2):
            rows = slice(g_i * per, (g_i + 1) * per)
            ti = tt if tt.numel() == 1 else tt[rows]
            ci = None if clip is None else (clip if clip.shape[0] == 1 else clip[rows])
            ref = self.reference_for(info)
            outs.append(self._generate(x[rows], ti, context[rows], ci, ref, bool(info.get("uncond")), pctx))
        return torch.cat(outs)
