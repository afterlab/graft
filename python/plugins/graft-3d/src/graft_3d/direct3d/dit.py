"""The Direct3D-V3 sparse DiT (ported from DreamTechAI/Direct3D-V3 `direct3d/models/sparse_dit.py` and `sparse_atten.py`,
MIT; see SOURCE.md).

The tokens are the occupied 8^3 patches of the SDF grid (one value per voxel, 512 per patch). Each block modulates with
the time (adaLN, six vectors), runs self-attention in 3-D windows with rotary positions (half the heads in the plain
windows, half in windows shifted by half a window), cross-attention to the DINOv3 tokens and an MLP; the second half of
the blocks takes a skip connection from the first half (U-ViT style). The pixel decoder then turns each token back into
its 512 SDF values. flash-attn's variable-length calls are replaced by one scaled-dot-product call per window. Norms run
in float32, as in the release; everything else in the weights' dtype.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_3d.direct3d.decoder import PixelAttentionDecoder


@dataclass(frozen=True)
class DitConfig:
    hidden_size: int = 1536
    context_dim: int = 5120
    depth: int = 22
    num_heads: int = 16
    patch_size: int = 8
    in_channels: int = 1
    decoder_hidden_size: int = 4
    num_decoder_blocks: int = 2
    qk_norm: bool = True
    qkv_bias: bool = False
    time_factor: float = 1000.0

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> "DitConfig":
        return cls(**data)


class LayerNorm(nn.LayerNorm):
    """Computed in float32, returned in the input's dtype."""

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = None if self.weight is None else self.weight.float()
        b = None if self.bias is None else self.bias.float()
        return F.layer_norm(x.float(), self.normalized_shape, w, b, self.eps).type_as(x)


class RMSNorm(nn.RMSNorm):
    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__(dim, eps=eps, elementwise_affine=elementwise_affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = None if self.weight is None else self.weight.float()
        return F.rms_norm(x.float(), self.normalized_shape, w, self.eps).type_as(x)


class Windows:
    """One window partition of the tokens: the order that groups them by window, its inverse and each window's length."""

    def __init__(self, coords: torch.Tensor, window: int, shift: int):
        shifted = coords.long() + shift
        counts = [math.ceil((int(m) + 1) / window) for m in shifted.amax(dim=0).tolist()]
        cell = shifted // window
        index = (cell[:, 0] * counts[1] + cell[:, 1]) * counts[2] + cell[:, 2]
        self.order = torch.argsort(index)
        self.inverse = torch.empty_like(self.order)
        self.inverse[self.order] = torch.arange(self.order.numel(), device=coords.device)
        lengths = torch.bincount(index)
        self.lengths = lengths[lengths > 0].tolist()


def window_partitions(coords: torch.Tensor, window: int, shift: int) -> tuple[Windows, Windows]:
    """The plain and the shifted partition of the patch coordinates `coords [N, 3]`."""
    return Windows(coords, window, 0), Windows(coords, window, shift)


def rope_tables(coords: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin `[N, head_dim / 2]` of the release's 3-D rotary embedding: per axis head_dim / 6 frequencies
    1 / 10000^(i / (head_dim / 6)), padded with zero phase."""
    per_axis = head_dim // 2 // 3
    freqs = 1.0 / (10000.0 ** (torch.arange(per_axis, dtype=torch.float32, device=coords.device) / per_axis))
    phases = (coords.float()[:, :, None] * freqs).reshape(coords.shape[0], -1)
    if phases.shape[1] < head_dim // 2:
        phases = F.pad(phases, (0, head_dim // 2 - phases.shape[1]))
    return phases.cos(), phases.sin()


def apply_rope(x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Rotate the interleaved pairs of `x [N, H, D]` (float32 maths, the input's dtype back)."""
    cos, sin = rope[0][:, None], rope[1][:, None]
    pairs = x.float().reshape(*x.shape[:-1], -1, 2)
    a, b = pairs[..., 0], pairs[..., 1]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).reshape(x.shape).to(x.dtype)


def windowed_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, windows: Windows) -> torch.Tensor:
    """Attention of `[N, H, D]` tokens within each window (one SDPA call per window)."""
    q, k, v = q[windows.order], k[windows.order], v[windows.order]
    out = torch.empty_like(q)
    start = 0
    for length in windows.lengths:
        part = slice(start, start + length)
        out[part] = F.scaled_dot_product_attention(q[part].transpose(0, 1)[None], k[part].transpose(0, 1)[None],
                                                   v[part].transpose(0, 1)[None])[0].transpose(0, 1)
        start += length
    return out[windows.inverse]


class Attention(nn.Module):
    """Self-attention: rotary positions, then q/k RMS norms, half the heads in the plain windows, half in the shifted ones."""

    def __init__(self, dim: int, num_heads: int, qkv_bias: bool, qk_norm: bool):
        super().__init__()
        if num_heads % 2:
            raise ValueError("split-window attention needs an even number of heads")
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.to_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_k = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_v = nn.Linear(dim, dim, bias=qkv_bias)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], windows: tuple[Windows, Windows]) -> torch.Tensor:
        n = x.shape[0]
        shape = (n, self.num_heads, self.head_dim)
        q, k, v = self.to_q(x).reshape(shape), self.to_k(x).reshape(shape), self.to_v(x).reshape(shape)
        q, k = self.q_norm(apply_rope(q, rope)), self.k_norm(apply_rope(k, rope))
        h = self.num_heads // 2
        out = torch.cat([windowed_attention(q[:, :h], k[:, :h], v[:, :h], windows[0]),
                         windowed_attention(q[:, h:], k[:, h:], v[:, h:], windows[1])], dim=1)
        return self.out_proj(out.reshape(n, -1))


class CrossAttention(nn.Module):
    def __init__(self, dim: int, context_dim: int, num_heads: int, qkv_bias: bool, qk_norm: bool):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.to_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_k = nn.Linear(context_dim, dim, bias=qkv_bias)
        self.to_v = nn.Linear(context_dim, dim, bias=qkv_bias)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """`x [N, C]` tokens attend to `context [L, context_dim]`."""
        q = self.q_norm(self.to_q(x).reshape(x.shape[0], self.num_heads, self.head_dim))
        k = self.k_norm(self.to_k(context).reshape(context.shape[0], self.num_heads, self.head_dim))
        v = self.to_v(context).reshape(context.shape[0], self.num_heads, self.head_dim)
        out = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None])
        return self.out_proj(out[0].transpose(0, 1).reshape(x.shape[0], -1))


class MLP(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1 = nn.Linear(width, width * 4)
        self.fc2 = nn.Linear(width * 4, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, cfg: DitConfig, skip: bool):
        super().__init__()
        c = cfg.hidden_size
        self.norm1 = LayerNorm(c, elementwise_affine=True)
        self.attn1 = Attention(c, cfg.num_heads, cfg.qkv_bias, cfg.qk_norm)
        self.norm2 = LayerNorm(c, elementwise_affine=True)
        self.attn2 = CrossAttention(c, cfg.context_dim, cfg.num_heads, cfg.qkv_bias, cfg.qk_norm)
        self.norm3 = LayerNorm(c, elementwise_affine=True)
        if skip:
            self.skip_norm = LayerNorm(c, elementwise_affine=True)
            self.skip_linear = nn.Linear(2 * c, c)
        else:
            self.skip_linear = None
        self.mlp = MLP(c)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(c, 6 * c))

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor, rope, windows, skip: torch.Tensor | None) -> torch.Tensor:
        if self.skip_linear is not None:
            x = self.skip_norm(self.skip_linear(torch.cat([skip, x], dim=-1)))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(t).chunk(6, dim=-1)
        x = x + self.attn1(self.norm1(x) * (1 + scale_msa) + shift_msa, rope, windows) * gate_msa
        x = x + self.attn2(self.norm2(x), context)
        return x + self.mlp(self.norm3(x) * (1 + scale_mlp) + shift_mlp) * gate_mlp


def timestep_features(t: torch.Tensor, dim: int) -> torch.Tensor:
    """`[B, dim]` sin then cos of t at frequencies exp(-ln(10000) i / (dim / 2))."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    angles = t.float()[:, None] * freqs[None]
    out = torch.cat([angles.sin(), angles.cos()], dim=-1)
    return F.pad(out, (0, 1)) if dim % 2 else out


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.hidden = hidden
        self.mlp = nn.Sequential(nn.Linear(hidden, 4 * hidden), nn.GELU(), nn.Linear(4 * hidden, hidden))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(timestep_features(t, self.hidden).to(self.mlp[0].weight.dtype))


class SparseDiT(nn.Module):
    """x0 prediction: `forward(x [N, 512], coords [N, 3], t [1] in 0..1 (0 = noise), context [L, C], windows, rope)` -> SDF
    `[N, 512]` in -1..1. `prepare(coords, window, shift)` gives the windows and the rotary tables once per stage."""

    def __init__(self, cfg: DitConfig, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.cfg = cfg
        c, p3 = cfg.hidden_size, cfg.patch_size**3
        self.x_embedder = nn.Linear(cfg.in_channels * p3, c)
        self.t_embedder = TimestepEmbedder(c)
        self.blocks = nn.ModuleList([Block(cfg, skip=i > cfg.depth // 2) for i in range(cfg.depth)])
        self.decoder = PixelAttentionDecoder(cfg, Attention, MLP, LayerNorm)
        self.to(dtype)

    def prepare(self, coords: torch.Tensor, window: int, shift: int) -> tuple[tuple[Windows, Windows], tuple[torch.Tensor, torch.Tensor]]:
        return window_partitions(coords, window, shift), rope_tables(coords, self.cfg.hidden_size // self.cfg.num_heads)

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor, windows, rope) -> torch.Tensor:
        dtype = self.x_embedder.weight.dtype
        x, context = x.to(dtype), context.to(dtype)
        temb = self.t_embedder(t.to(dtype) * self.cfg.time_factor)  # the release scales t in the compute dtype
        s = self.x_embedder(x)
        half = self.cfg.depth // 2
        skips: list[torch.Tensor] = []
        for i, block in enumerate(self.blocks):
            s = block(s, temb, context, rope, windows, skips.pop() if i > half else None)
            if i < half:
                skips.append(s)
        out = self.decoder(x.reshape(x.shape[0], self.cfg.patch_size**3, self.cfg.in_channels), s, rope, windows)
        return out.squeeze(-1).clamp(-1.0, 1.0)
