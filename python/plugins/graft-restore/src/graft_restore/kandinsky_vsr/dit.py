"""The Kandinsky 6 SR transformer (1.41B, text-free): AdaLN-modulated self-attention and feed-forward blocks over the KVAE
latent of a tile, its input the noisy latent beside a zero anchor latent and mask, its output n_grid predictions per
channel for the pi-Flow policy. The time embedding and every modulation stay float32; the residual stream is in the
compute dtype, the norms and the rotary embedding in float32, as in the release.

After diffusers' transformer_kandinsky6_sr.py (Apache-2.0); see SOURCE.md.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_restore.kandinsky_vsr import nabla
from graft_restore.kandinsky_vsr.config import FRACTAL, DiTConfig


def scale_shift(normed: torch.Tensor, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    shape = (scale.shape[0],) + (1,) * (x.ndim - 2) + (scale.shape[-1],)
    return (normed * (scale.reshape(shape).float() + 1.0) + shift.reshape(shape).float()).to(x.dtype)


def gate_sum(x: torch.Tensor, out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    gate = gate.reshape((gate.shape[0],) + (1,) * (x.ndim - 2) + (gate.shape[-1],))
    return (x.float() + gate.float() * out.float()).to(x.dtype)


def rotate(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """Interleaved rotary embedding in float32: x [B, S, H, D], rope [S, 1, D/2, 2, 2]."""
    x2 = x.reshape(*x.shape[:-1], -1, 1, 2).float()
    return (rope * x2).sum(dim=-1).reshape(*x.shape).to(x.dtype)


def rope_table(axes: tuple[int, int, int], scale: tuple[float, float, float], shape: tuple[int, int, int], device) -> torch.Tensor:
    """[T, H, W, 1, D/2, 2, 2] rotation matrices of the token grid (positions divided by scale per axis)."""
    parts = []
    for d, s, n in zip(axes, scale, shape):
        freq = torch.exp(-math.log(10000.0) * torch.arange(d // 2, dtype=torch.float32, device=device) / (d // 2))
        parts.append(torch.outer(torch.arange(n, dtype=torch.float32, device=device), freq) / s)
    t, h, w = shape
    angles = torch.cat([parts[0].view(t, 1, 1, -1).expand(t, h, w, -1), parts[1].view(1, h, 1, -1).expand(t, h, w, -1),
                        parts[2].view(1, 1, w, -1).expand(t, h, w, -1)], dim=-1)
    cos, sin = torch.cos(angles), torch.sin(angles)
    return torch.stack([cos, -sin, sin, cos], dim=-1).view(t, h, w, -1, 2, 2).unsqueeze(-4)


def to_blocks(x: torch.Tensor, shape: tuple[int, int, int], dim: int) -> torch.Tensor:
    """Grid axes (T, H, W) at dim -> one token axis in the order (T, H/8, W/8, 8, 8)."""
    t, h, w = shape
    g = FRACTAL
    x = x.reshape(*x.shape[:dim], t, h // g, g, w // g, g, *x.shape[dim + 3:])
    d = dim
    x = x.permute(*range(d), d, d + 1, d + 3, d + 2, d + 4, *range(d + 5, x.ndim))
    return x.flatten(dim, dim + 4)


def from_blocks(x: torch.Tensor, shape: tuple[int, int, int], dim: int) -> torch.Tensor:
    t, h, w = shape
    g = FRACTAL
    x = x.reshape(*x.shape[:dim], t, h // g, w // g, g, g, *x.shape[dim + 1:])
    d = dim
    x = x.permute(*range(d), d, d + 1, d + 3, d + 2, d + 4, *range(d + 5, x.ndim))
    return x.reshape(*x.shape[:dim], t, h, w, *x.shape[dim + 5:])


class TimestepEmbedder(nn.Module):
    def __init__(self, dim: int, time_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(dim, time_dim)
        self.linear_2 = nn.Linear(time_dim, time_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class TimeEmbeddings(nn.Module):
    """Sinusoidal (cos, sin) embedding of the timestep on the 0..1000 scale, then two linears; float32."""

    def __init__(self, dim: int, time_dim: int):
        super().__init__()
        self.dim = dim
        self.timestep_embedder = TimestepEmbedder(dim, time_dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freq = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        arg = t[:, None].float() * freq[None]
        emb = torch.cat([torch.cos(arg), torch.sin(arg)], dim=-1)
        return self.timestep_embedder(emb.to(self.timestep_embedder.linear_1.weight.dtype))


class Modulation(nn.Module):
    def __init__(self, time_dim: int, dim: int, n: int):
        super().__init__()
        self.out_layer = nn.Linear(time_dim, n * dim)

    def forward(self, temb: torch.Tensor) -> torch.Tensor:
        return self.out_layer(F.silu(temb.to(self.out_layer.weight.dtype)))


class Attention(nn.Module):
    def __init__(self, dim: int, head_dim: int):
        super().__init__()
        self.heads = dim // head_dim
        self.to_query = nn.Linear(dim, dim)
        self.to_key = nn.Linear(dim, dim)
        self.to_value = nn.Linear(dim, dim)
        self.query_norm = nn.RMSNorm(head_dim)
        self.key_norm = nn.RMSNorm(head_dim)
        self.out_layer = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, rope: torch.Tensor, sta: torch.Tensor, threshold: float) -> torch.Tensor:
        q = self.to_query(x).unflatten(-1, (self.heads, -1))
        k = self.to_key(x).unflatten(-1, (self.heads, -1))
        v = self.to_value(x).unflatten(-1, (self.heads, -1))
        q = rotate(self.query_norm(q.float()).type_as(q), rope)
        k = rotate(self.key_norm(k.float()).type_as(k), rope)
        y = nabla.attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), sta, threshold)
        return self.out_layer(y.transpose(1, 2).flatten(2, 3))


class FeedForward(nn.Module):
    """diffusers' FeedForward(activation_fn="gelu", bias=False): net.0.proj, exact GELU, net.2."""

    def __init__(self, dim: int, ff: int):
        super().__init__()
        self.net = nn.ModuleList([nn.Module(), nn.Identity(), nn.Linear(ff, dim, bias=False)])
        self.net[0].proj = nn.Linear(dim, ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net[2](F.gelu(self.net[0].proj(x)))


class Block(nn.Module):
    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.visual_modulation = Modulation(cfg.time_dim, cfg.dim, 6)
        self.self_attention_norm = nn.LayerNorm(cfg.dim, elementwise_affine=False)
        self.self_attention = Attention(cfg.dim, cfg.head_dim)
        self.feed_forward_norm = nn.LayerNorm(cfg.dim, elementwise_affine=False)
        self.feed_forward = FeedForward(cfg.dim, cfg.ff)

    def forward(self, x: torch.Tensor, temb: torch.Tensor, rope: torch.Tensor, sta: torch.Tensor, threshold: float) -> torch.Tensor:
        sa, ff = torch.chunk(self.visual_modulation(temb), 2, dim=-1)
        shift, scale, gate = torch.chunk(sa, 3, dim=-1)
        h = scale_shift(self.self_attention_norm(x.float()), x, scale, shift)
        x = gate_sum(x, self.self_attention(h, rope, sta, threshold), gate)
        shift, scale, gate = torch.chunk(ff, 3, dim=-1)
        return gate_sum(x, self.feed_forward(scale_shift(self.feed_forward_norm(x.float()), x, scale, shift)), gate)


class VisualEmbeddings(nn.Module):
    def __init__(self, cin: int, dim: int):
        super().__init__()
        self.in_layer = nn.Linear(cin, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.in_layer(x)


class OutLayer(nn.Module):
    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.modulation = Modulation(cfg.time_dim, cfg.dim, 2)
        self.norm = nn.LayerNorm(cfg.dim, elementwise_affine=False)
        self.out_layer = nn.Linear(cfg.dim, cfg.out_dim)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        shift, scale = torch.chunk(self.modulation(temb), 2, dim=-1)
        return self.out_layer(scale_shift(self.norm(x.float()), x, scale, shift))


class SRTransformer(nn.Module):
    """[B, T, H, W, 64] noisy latent (H and W multiples of 8) and [B] timesteps (0..1000) -> [B, T, H, W, n_grid x 64]."""

    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.cfg = cfg
        self.time_embeddings = TimeEmbeddings(cfg.dim, cfg.time_dim)
        self.pooled_bias = nn.Parameter(torch.zeros(cfg.time_dim))  # the empty caption's pooled projection, folded in by the release
        self.visual_embeddings = VisualEmbeddings(2 * cfg.in_dim + 1, cfg.dim)
        self.visual_transformer_blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.blocks)])
        self.out_layer = OutLayer(cfg)

    def forward(self, latent: torch.Tensor, t: torch.Tensor, check: Callable[[], None] | None = None) -> torch.Tensor:
        cfg = self.cfg
        b, frames, h, w, c = latent.shape
        if h % FRACTAL or w % FRACTAL:
            raise ValueError(f"nabla attention needs a token grid divisible by {FRACTAL}, not {h} x {w}")
        dtype = self.visual_embeddings.in_layer.weight.dtype
        temb = self.time_embeddings(t) + self.pooled_bias.float()
        zeros = latent.new_zeros((b, frames, h, w, c + 1))
        x = self.visual_embeddings(torch.cat([latent, zeros], dim=-1).to(dtype))
        shape = (frames, h, w)
        rope = to_blocks(rope_table(cfg.axes_dims, cfg.rope_scale, shape, latent.device), shape, 0)
        x = to_blocks(x, shape, 1)
        sta = nabla.sliding_tile_mask(frames, h // FRACTAL, w // FRACTAL, cfg.window, latent.device)
        for block in self.visual_transformer_blocks:
            if check is not None:
                check()
            x = block(x, temb, rope, sta, cfg.threshold)
        return self.out_layer(from_blocks(x, shape, 1), temb)
