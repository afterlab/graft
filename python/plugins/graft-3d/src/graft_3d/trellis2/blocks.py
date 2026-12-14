"""Transformer pieces shared by the TRELLIS.2 flow models (ported from microsoft/TRELLIS.2, MIT; see SOURCE.md).

The dense and the sparse (structured-latent) transformers of the release compute the same block on a token sequence; the
sparse one only differs in how a batch of variable-length sequences is laid out. Here every block works on one dense
`[B, L, C]` sequence and the structured-latent model runs each sample of a batch as its own sequence, which is what the
release's varlen flash-attention computes. Attention goes through `graft_core.components.attention.attention` (PyTorch
SDPA). Parameter names match the release's checkpoints.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_core.components.attention import attention


class LayerNorm32(nn.LayerNorm):
    """LayerNorm computed in float32, returned in the input dtype."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).to(x.dtype)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden: int, freq_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(freq_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.freq_dim = freq_dim

    @staticmethod
    def embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / half).to(t.device)
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.embedding(t, self.freq_dim).to(self.mlp[0].weight.dtype))


def rope_phases(coords: torch.Tensor, head_dim: int, freq: tuple[float, float] = (1.0, 10000.0)) -> torch.Tensor:
    """Complex rotary phases `[L, head_dim / 2]` for integer 3-D positions `coords [L, 3]` (padded with unit phases)."""
    freq_dim = head_dim // 2 // 3
    freqs = freq[0] / (freq[1] ** (torch.arange(freq_dim, dtype=torch.float32, device=coords.device) / freq_dim))
    angles = torch.outer(coords.reshape(-1).float(), freqs)
    phases = torch.polar(torch.ones_like(angles), angles).reshape(coords.shape[0], -1)
    pad = head_dim // 2 - phases.shape[1]
    if pad > 0:
        phases = torch.cat([phases, torch.polar(torch.ones(coords.shape[0], pad, device=coords.device),
                                                torch.zeros(coords.shape[0], pad, device=coords.device))], dim=1)
    return phases


def apply_rope(x: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
    """`x [B, L, H, D]` rotated by `phases [L, D / 2]`."""
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(xc * phases[:, None, :]).reshape(x.shape).to(x.dtype)


class MultiHeadRMSNorm(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(heads, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (F.normalize(x.float(), dim=-1) * self.gamma * self.scale).to(x.dtype)


class Attention(nn.Module):
    """Self-attention (`to_qkv`, optional rotary phases) or cross-attention to a context (`to_q`, `to_kv`)."""

    def __init__(self, channels: int, heads: int, ctx_channels: int | None = None, *, cross: bool = False, qk_rms_norm: bool = False):
        super().__init__()
        self.heads, self.cross = heads, cross
        self.head_dim = channels // heads
        if cross:
            self.to_q = nn.Linear(channels, channels)
            self.to_kv = nn.Linear(ctx_channels or channels, channels * 2)
        else:
            self.to_qkv = nn.Linear(channels, channels * 3)
        if qk_rms_norm:
            self.q_rms_norm = MultiHeadRMSNorm(self.head_dim, heads)
            self.k_rms_norm = MultiHeadRMSNorm(self.head_dim, heads)
        self.to_out = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None, phases: torch.Tensor | None = None) -> torch.Tensor:
        b, length, _ = x.shape
        if self.cross:
            q = self.to_q(x).reshape(b, length, self.heads, -1)
            k, v = self.to_kv(context).reshape(b, context.shape[1], 2, self.heads, -1).unbind(dim=2)
        else:
            q, k, v = self.to_qkv(x).reshape(b, length, 3, self.heads, -1).unbind(dim=2)
        if hasattr(self, "q_rms_norm"):
            q, k = self.q_rms_norm(q), self.k_rms_norm(k)
        if phases is not None:
            q, k = apply_rope(q, phases), apply_rope(k, phases)
        h = attention(q, k, v, layout="bshd")
        return self.to_out(h.reshape(b, length, -1))


class FeedForward(nn.Module):
    def __init__(self, channels: int, hidden: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class ModulatedCrossBlock(nn.Module):
    """Self-attention + cross-attention + MLP with adaptive layer norm (shared modulation plus a per-block offset when
    `share_mod`, else a per-block modulation MLP)."""

    def __init__(self, channels: int, ctx_channels: int, heads: int, mlp_hidden: int, *, share_mod: bool, qk_rms_norm: bool,
                 qk_rms_norm_cross: bool):
        super().__init__()
        self.share_mod = share_mod
        self.norm1 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.norm2 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm3 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.self_attn = Attention(channels, heads, qk_rms_norm=qk_rms_norm)
        self.cross_attn = Attention(channels, heads, ctx_channels, cross=True, qk_rms_norm=qk_rms_norm_cross)
        self.mlp = FeedForward(channels, mlp_hidden)
        if share_mod:
            self.modulation = nn.Parameter(torch.zeros(6 * channels))
        else:
            self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(channels, 6 * channels))

    def forward(self, x: torch.Tensor, mod: torch.Tensor, context: torch.Tensor, phases: torch.Tensor | None) -> torch.Tensor:
        if self.share_mod:
            chunks = (self.modulation + mod).type(mod.dtype).chunk(6, dim=1)
        else:
            chunks = self.adaLN_modulation(mod).chunk(6, dim=1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (c.unsqueeze(1) for c in chunks)
        h = self.norm1(x) * (1 + scale_msa) + shift_msa
        x = x + self.self_attn(h, phases=phases) * gate_msa
        x = x + self.cross_attn(self.norm2(x), context)
        h = self.norm3(x) * (1 + scale_mlp) + shift_mlp
        return x + self.mlp(h) * gate_mlp
