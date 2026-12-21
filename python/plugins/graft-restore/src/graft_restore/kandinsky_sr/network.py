"""The Kandinsky ImageSR 2.0 / Flash transformer: the release's `KandinskyImageSRBakedTransformer3DModel` with the tensor names
of its files, run as its single-image path (`fast.predict`): the residual stream in float32, the projections in the compute
dtype under autocast, the baked tables picked by timestep row.

Built from diffusers' Kandinsky 5 visual blocks (Apache-2.0) as the release does (MIT); see SOURCE.md.
"""

from __future__ import annotations

import math
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_core.toolkit.attention import attention
from graft_restore.kandinsky_sr import neighborhood as na
from graft_restore.kandinsky_sr.config import BRIDGE_AT, LATENT, PATCH, WINDOW, SRConfig

FF_CHUNK = 32768  # tokens per feed-forward call (bounds its 4x-wide activations)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int, packed: bool):
        super().__init__()
        inner = heads * head_dim
        self.heads, self.head_dim, self.packed = heads, head_dim, packed
        if packed:
            self.qkv = nn.Linear(dim, 3 * inner)
        else:
            self.to_query = nn.Linear(dim, inner)
            self.to_key = nn.Linear(dim, inner)
            self.to_value = nn.Linear(dim, inner)
        self.query_norm = nn.RMSNorm(head_dim)
        self.key_norm = nn.RMSNorm(head_dim)
        self.out_layer = nn.Linear(inner, dim)

    def project(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.packed:
            return self.qkv(x).chunk(3, -1)
        return self.to_query(x), self.to_key(x), self.to_value(x)


class FeedForward(nn.Module):
    def __init__(self, dim: int, width: int):
        super().__init__()
        self.in_layer = nn.Linear(dim, width, bias=False)
        self.out_layer = nn.Linear(width, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_layer(F.gelu(self.in_layer(x)))


class Block(nn.Module):
    def __init__(self, cfg: SRConfig, i: int):
        super().__init__()
        rows = len(cfg.timesteps)
        self.self_attention = Attention(cfg.dim, cfg.heads[i], cfg.head_dim, cfg.flash)
        self.feed_forward = FeedForward(cfg.dim, cfg.ff[i])
        self.register_buffer("visual_modulation_table", torch.zeros(rows, 6 * cfg.dim))
        self.register_buffer("xattn_bias_table", torch.zeros(rows, cfg.dim))
        self.flash, self.compute = cfg.flash, torch.float32  # the compute dtype, set by KandinskySR

    def forward(self, x: torch.Tensor, row: int, cos: torch.Tensor, sin: torch.Tensor, grid: tuple[int, int, int], how) -> torch.Tensor:
        """One block on the float32 residual stream `x` [1, h*w, dim], in place; `grid` is (h, w, window). Every weight of the
        block is used inside this call, so a streamed block is on the card for it alone."""
        h, w, window = grid
        n, dtype = h * w, self.compute
        m = self.visual_modulation_table[row].view(1, 1, -1).chunk(6, -1)
        a = self.self_attention
        q, k, v = (p.reshape(1, n, a.heads, a.head_dim) for p in a.project(_modulate(x, m[0], m[1], dtype)))
        q, k = _rotate(q, a.query_norm, cos, sin), _rotate(k, a.key_norm, cos, sin)
        if self.flash:
            y = na.neighborhood(*(t.reshape(1, h, w, a.heads, a.head_dim) for t in (q, k, v)), window, how)
        else:
            y = attention(q, k, v, layout="bshd")
        del q, k, v
        x.addcmul_(a.out_layer(y.reshape(1, n, -1)).float(), m[2].float())
        x.add_(self.xattn_bias_table[row].float())
        del y
        for part in x.split(FF_CHUNK, dim=1):
            part.addcmul_(self.feed_forward(_modulate(part, m[3], m[4], dtype)).float(), m[5].float())
        return x


class Embeddings(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.in_layer = nn.Linear(LATENT * PATCH * PATCH, dim)


class Modulation(nn.Module):
    def __init__(self, time_dim: int, dim: int, n: int):
        super().__init__()
        self.out_layer = nn.Linear(time_dim, n * dim)


class OutLayer(nn.Module):
    def __init__(self, cfg: SRConfig):
        super().__init__()
        self.modulation = Modulation(cfg.time_dim, cfg.dim, 2)
        self.out_layer = nn.Linear(cfg.dim, LATENT * PATCH * PATCH)


def rope(h: int, w: int, axes: tuple[int, int, int], device) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin `[h*w, 1, head_dim/2]` of the 3-D rotary embedding at frame 0 (the time axis' angles are zero)."""
    def freqs(d: int) -> torch.Tensor:
        n = d // 2
        return torch.exp(-math.log(10000.0) * torch.arange(n, device=device, dtype=torch.float32) / n)

    angles = torch.zeros(h, w, sum(axes) // 2, device=device)
    a, b = axes[0] // 2, (axes[0] + axes[1]) // 2
    angles[:, :, a:b] = torch.arange(h, device=device, dtype=torch.float32)[:, None, None] * freqs(axes[1])
    angles[:, :, b:] = torch.arange(w, device=device, dtype=torch.float32)[None, :, None] * freqs(axes[2])
    angles = angles.reshape(h * w, 1, -1)
    return angles.cos(), angles.sin()


def _rotate(t: torch.Tensor, norm: nn.RMSNorm, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    dtype = t.dtype
    t = F.rms_norm(t.float(), (t.shape[-1],), norm.weight.float(), eps=norm.eps).to(dtype).float()
    x0, x1 = t[..., 0::2], t[..., 1::2]
    return torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), -1).flatten(-2).to(dtype)


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return (F.layer_norm(x, (x.shape[-1],)) * (1 + scale.float()) + shift.float()).to(dtype)


class KandinskySR(nn.Module):
    def __init__(self, cfg: SRConfig, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.cfg, self.dtype = cfg, dtype
        self.visual_embeddings = Embeddings(cfg.dim)
        self.visual_transformer_blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.blocks))
        for block in self.visual_transformer_blocks:
            block.compute = dtype
        if cfg.flash:
            self.bridge = nn.Linear(cfg.dim, cfg.dim, bias=False)
            self.register_buffer("bridge_bias", torch.zeros(cfg.dim))
        self.out_layer = OutLayer(cfg)
        self.register_buffer("time_embed_table", torch.zeros(len(cfg.timesteps), cfg.time_dim))

    def forward(self, latent: torch.Tensor, row: int, check=None) -> torch.Tensor:
        """Release-scaled latent `[1, 16, H, W]` (H, W even) -> the predicted velocity, same shape, float32."""
        device = self.visual_embeddings.in_layer.weight.device
        half = self.dtype in (torch.bfloat16, torch.float16)
        cast = torch.autocast(device.type, dtype=self.dtype) if half else nullcontext()
        with torch.inference_mode(), cast:
            return self._forward(latent.to(device), row, check)

    def _forward(self, latent: torch.Tensor, row: int, check) -> torch.Tensor:
        cfg, dtype = self.cfg, self.dtype
        _, c, hh, ww = latent.shape
        h, w = hh // PATCH, ww // PATCH
        n = h * w
        tokens = latent.reshape(1, c, h, PATCH, w, PATCH).permute(0, 2, 4, 3, 5, 1).reshape(1, n, c * PATCH * PATCH)
        x = self.visual_embeddings.in_layer(tokens.to(dtype)).float()
        cos, sin = rope(h, w, cfg.axes_dims, x.device)
        window = min(WINDOW, h, w)
        window -= 1 - window % 2
        how = na.plan(h, w, window, x.device, math.gcd(*cfg.heads)) if cfg.flash else None
        for i, block in enumerate(self.visual_transformer_blocks):
            if check is not None:
                check()
            if cfg.flash and i == BRIDGE_AT:
                x.add_(self.bridge(x.to(dtype)).float()).add_(self.bridge_bias.float())
            x = block(x, row, cos, sin, (h, w, window), how)
        shift, scale = self.out_layer.modulation.out_layer(F.silu(self.time_embed_table[row][None])).chunk(2, -1)
        out = self.out_layer.out_layer((F.layer_norm(x, (cfg.dim,)) * (1 + scale.float()) + shift.float()).to(dtype)).float()
        return out.reshape(1, h, w, c, PATCH, PATCH).permute(0, 3, 1, 4, 2, 5).reshape(1, c, hh, ww)
