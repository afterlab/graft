# Adapted from OzzyGT/flito_custom_blocks (Copyright 2026 The HuggingFace Team, Apache-2.0), layers_flito.py and transformer_flito.py (FLiToRMSNorm); see SOURCE.md.
"""Building blocks of the FLiTo networks: RMS norm, Fourier features, MLPs, the perceiver attention and windowed self-attention.

Module names follow the converted weights (OzzyGT/flito_1step_diffusers), so its keys load as they are. Attention runs through
Graft's one call site, always exact (the decoders' outputs are thresholded and the one-step generator is sensitive to small changes).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_core.toolkit.attention import attention


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """`[B, S, H, D]` in and out."""
    return attention(q, k, v, mask=mask, layout="bshd", exact=True)


class RMSNorm(nn.Module):
    """Normalises in float32, casts back to the input dtype, then applies the scale."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * h.type_as(x)


class Fourier(nn.Module):
    """[x (optional), sin(x f), cos(x f)] with f = 2^linspace(min, max, n), coordinate-major. The frequencies stay float32 (not a
    buffer, so a cast of the module leaves them): the highest is 2^12, and a rounded one moves the features by whole periods."""

    def __init__(self, num_freqs: int, min_log2: float, max_log2: float, include_input: bool):
        super().__init__()
        self.include_input = include_input
        self.freqs = 2.0 ** torch.linspace(min_log2, max_log2, steps=num_freqs, dtype=torch.float32)
        self.out_dim = (3 if include_input else 0) + 6 * num_freqs

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        angles = (pos.float().unsqueeze(-1) * self.freqs.to(pos.device)).flatten(-2)
        out = [torch.sin(angles), torch.cos(angles)]
        if self.include_input:
            out.insert(0, pos)
        return torch.cat(out, dim=-1)


class GeluMLP(nn.Module):
    def __init__(self, dim: int, inner: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, inner)
        self.fc2 = nn.Linear(inner, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class PackedSwiGLU(nn.Module):
    """proj_out(silu(a) * b), [a, b] = proj_in(x) split in half."""

    def __init__(self, dim: int, inner: int, bias: bool = False):
        super().__init__()
        self.inner = inner
        self.proj_in = nn.Linear(dim, 2 * inner, bias=bias)
        self.proj_out = nn.Linear(inner, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.proj_in(x).split(self.inner, dim=-1)
        return self.proj_out(F.silu(gate) * up)


class OutputHead(nn.Module):
    """LayerNorm, SwiGLU, LayerNorm, Linear."""

    def __init__(self, dim: int, out_dim: int, mlp_bias: bool = False):
        super().__init__()
        self.norm_in = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = PackedSwiGLU(dim, dim, bias=mlp_bias)
        self.norm_out = nn.LayerNorm(dim, eps=1e-6)
        self.proj_out = nn.Linear(dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_out(self.norm_out(self.mlp(self.norm_in(x))))


class PerceiverAttention(nn.Module):
    """Multi-head attention with q/k RMS norm over all heads together (eps 1e-8); cross-attention also layer-norms its query and
    context inputs (eps 1e-5) before the projections."""

    def __init__(self, query_dim: int, inner_dim: int, heads: int, context_dim: int | None = None):
        super().__init__()
        self.heads = heads
        self.cross = context_dim is not None
        context_dim = context_dim if self.cross else query_dim
        if self.cross:
            self.norm_query_in = nn.LayerNorm(query_dim, eps=1e-5)
            self.norm_context_in = nn.LayerNorm(context_dim, eps=1e-5)
        self.to_q = nn.Linear(query_dim, inner_dim)
        self.to_k = nn.Linear(context_dim, inner_dim)
        self.to_v = nn.Linear(context_dim, inner_dim)
        self.norm_q = RMSNorm(inner_dim, eps=1e-8)
        self.norm_k = RMSNorm(inner_dim, eps=1e-8)
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, query_dim)])

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None, mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.cross:
            q_in, c = self.norm_query_in(x), self.norm_context_in(context)
        else:
            q_in = c = x
        q = self.norm_q(self.to_q(q_in)).unflatten(-1, (self.heads, -1))
        k = self.norm_k(self.to_k(c)).unflatten(-1, (self.heads, -1))
        v = self.to_v(c).unflatten(-1, (self.heads, -1))
        return self.to_out[0](attend(q, k, v, mask).flatten(2, 3).to(q.dtype))


def window_partition(coords: torch.Tensor, cell: float, shift: float):
    """Points grouped by the cubic window of side `cell` they fall in after a shift: (order of the points sorted by window, the window
    of each sorted point, its place in its window, the number of windows, the longest window, the points per window)."""
    cells = torch.floor((coords + shift) / cell).long()
    _, window_of, lengths = torch.unique(cells, dim=0, return_inverse=True, return_counts=True)
    order = torch.argsort(window_of, stable=True)
    ids = window_of[order]
    starts = torch.cumsum(lengths, 0) - lengths
    position = torch.arange(coords.shape[0], device=coords.device) - starts[ids]
    return order, ids, position, lengths.shape[0], int(lengths.max()), lengths


def windowed_self_attention(attn: PerceiverAttention, x: torch.Tensor, partition) -> torch.Tensor:
    """Self-attention among the points of each window (`x [N, C]`, `partition` from window_partition)."""
    order, ids, position, count, longest, lengths = partition
    padded = x.new_zeros(count, longest, x.shape[-1])
    padded[ids, position] = x[order]
    mask = torch.arange(longest, device=x.device)[None] < lengths[:, None]
    out = attn(padded, mask=mask[:, None, None, :])
    result = torch.empty_like(x)
    result[order] = out[ids, position]
    return result
