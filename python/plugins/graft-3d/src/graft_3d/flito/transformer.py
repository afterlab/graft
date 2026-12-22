# Adapted from OzzyGT/flito_custom_blocks (Copyright 2026 The HuggingFace Team, Apache-2.0), transformer_flito.py and diffusers' TimestepEmbedding; see SOURCE.md.
"""The FLiTo generator: a mean-flow DiT that predicts the mean velocity of the 8192 LiTo latent tokens over [t, t_end] from the image
tokens (noise at t = 0, data at t = 1). The sequence is [latent tokens | image tokens | time tokens] under full self-attention; the
latent tokens get no position (an unordered set); the time tokens embed t, t_end and their difference, each repeated, plus a learned
position table. Blocks are pre-norm self-attention and SwiGLU with learned per-channel residual scales (no adaLN).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_3d.flito.layers import RMSNorm, attend


@dataclass(frozen=True)
class TransformerConfig:
    num_latents: int = 8192
    latent_channels: int = 32
    cond_channels: int = 5120
    hidden_dim: int = 1536
    num_layers: int = 30
    num_attention_heads: int = 24
    ffn_inner_dim: int = 3072
    num_time_tokens: int = 32
    frequency_dim: int = 256

    def to_json(self) -> dict:
        return asdict(self)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=1e-8)
        self.norm_k = RMSNorm(dim, eps=1e-8)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # q and k are normalised over all heads together, before the split.
        q = self.norm_q(self.to_q(x)).unflatten(-1, (self.heads, -1))
        k = self.norm_k(self.to_k(x)).unflatten(-1, (self.heads, -1))
        v = self.to_v(x).unflatten(-1, (self.heads, -1))
        return self.to_out[0](attend(q, k, v).flatten(2, 3).to(q.dtype))


class SwiGLU(nn.Module):
    def __init__(self, dim: int, inner: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, inner, bias=False)
        self.up_proj = nn.Linear(dim, inner, bias=False)
        self.down_proj = nn.Linear(inner, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, inner: int):
        super().__init__()
        self.norm1 = RMSNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.norm2 = RMSNorm(dim, eps=1e-6)
        self.ff = SwiGLU(dim, inner)
        self.attn_scale = nn.Parameter(torch.zeros(dim))
        self.ff_scale = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn_scale * self.attn(self.norm1(x))
        return x + self.ff_scale * self.ff(self.norm2(x))


class TimestepMLP(nn.Module):
    def __init__(self, in_dim: int, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_dim, dim)
        self.linear_2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class TimeEmbedder(nn.Module):
    """A sinusoid (cos first, max period 1e4, t in [0, 1] as it is) then a SiLU MLP. The frequencies are the stored buffer, kept in
    float32: the released weights were trained with values that differ from a fresh computation in the last bits."""

    def __init__(self, dim: int, frequency_dim: int = 256):
        super().__init__()
        half = frequency_dim // 2
        self.register_buffer("freqs", torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half))
        self.timestep_embedder = TimestepMLP(frequency_dim, dim)

    def forward(self, t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        args = t.float()[:, None] * self.freqs.float()[None]
        return self.timestep_embedder(torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(dtype))


class Transformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_dim
        self.time_embed = nn.ModuleList([TimeEmbedder(d, cfg.frequency_dim) for _ in range(3)])
        self.time_pos_embed = nn.Parameter(torch.zeros(3 * cfg.num_time_tokens, d))
        self.latent_proj = nn.Linear(cfg.latent_channels, d)
        self.cond_proj_in = nn.Linear(cfg.cond_channels, d)
        self.cond_proj_out = nn.Linear(d, d)
        self.transformer_blocks = nn.ModuleList([Block(d, cfg.num_attention_heads, cfg.ffn_inner_dim) for _ in range(cfg.num_layers)])
        self.norm_out = RMSNorm(d, eps=1e-6)
        self.proj_out = nn.Linear(d, cfg.latent_channels)

    def forward(self, latents: torch.Tensor, cond: torch.Tensor, t: torch.Tensor, t_end: torch.Tensor) -> torch.Tensor:
        """The mean velocity `[B, num_latents, latent_channels]` of `latents` at `t` over [t, t_end] (`t`, `t_end`: `[1]` or `[B]`),
        given the image tokens `cond [B, L, cond_channels]`."""
        b, n, _ = latents.shape
        dtype = self.latent_proj.weight.dtype
        t, t_end = t.expand(b), t_end.expand(b)
        tokens = [emb(s, dtype)[:, None].expand(-1, self.cfg.num_time_tokens, -1)
                  for emb, s in zip(self.time_embed, (t, t_end, t_end - t))]
        time = torch.cat(tokens, dim=1) + self.time_pos_embed[None]
        c = self.cond_proj_out(F.gelu(self.cond_proj_in(cond.to(dtype)), approximate="tanh"))
        x = torch.cat([self.latent_proj(latents.to(dtype)), c, time], dim=1)
        for block in self.transformer_blocks:
            x = block(x)
        return self.proj_out(self.norm_out(x[:, :n]))
