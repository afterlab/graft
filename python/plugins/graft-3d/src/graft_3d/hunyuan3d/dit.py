"""The Hunyuan3D 2.1 shape DiT: a plain (no adaptive norm) transformer over the latent tokens with a time token,
U-Net style long skips, cross-attention to the image tokens and mixture-of-experts feed-forward layers.

Written from the Hunyuan3D 2.x reports and the checkpoint layout (see SOURCE.md). Per block: self-attention, cross-
attention to the DINOv2 tokens and a feed-forward layer, each pre-normed (LayerNorm with affine weights) and added
back; q and k are RMS-normed per head. The time embedding is one extra token in front of the latent tokens. The second
half of the blocks first fuses the output of the mirrored first-half block (`skip_linear` on the concatenation, then
`skip_norm`). The last blocks replace the MLP with routed experts (softmax gate, top-k) plus one shared expert.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_3d.hunyuan3d.config import Conventions, DiTConfig
from graft_core.components.attention import attention

EPS = 1e-6


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return (h * self.weight.float()).to(x.dtype)


class Attention(nn.Module):
    """Multi-head attention (no bias on q/k/v), per-head RMS norm of q and k, biased output.

    The checkpoint names the projections `to_q`, `to_k` and `to_v`, but they are the thirds of one fused projection whose
    output is split per head: every head owns 3 x head_dim neighbouring channels, its q, k and v in that order. So "to_q"
    holds q, k and v of the first heads. Cross-attention fuses k and v the same way; its q is a projection of its own.
    `conv.dit_fused_heads = False` reads the three as their names say (SOURCE.md tells how the layout shows in the weights).
    """

    def __init__(self, dim: int, heads: int, conv: Conventions, context: int | None = None):
        super().__init__()
        self.heads, self.conv = heads, conv
        head_dim = dim // heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(context or dim, dim, bias=False)
        self.to_v = nn.Linear(context or dim, dim, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        b, n, _ = x.shape
        ctx = x if context is None else context
        q, k, v = self.to_q(x), self.to_k(ctx), self.to_v(ctx)
        if not self.conv.dit_fused_heads:
            q, k, v = (t.view(b, t.shape[1], self.heads, -1) for t in (q, k, v))
        elif context is None:
            q, k, v = torch.cat([q, k, v], dim=-1).view(b, n, self.heads, -1).chunk(3, dim=-1)
        else:
            q = q.view(b, n, self.heads, -1)
            k, v = torch.cat([k, v], dim=-1).view(b, ctx.shape[1], self.heads, -1).chunk(2, dim=-1)
        return self.out_proj(attention(self.q_norm(q), self.k_norm(k), v, layout="bshd").reshape(b, n, -1))


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.gelu = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.gelu(self.fc1(x)))


class _GELUProj(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.proj = nn.Linear(dim, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj(x))


class Expert(nn.Module):
    """`net.0.proj` (GELU projection), `net.1` (no weights), `net.2` (output projection)."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.net = nn.ModuleList([_GELUProj(dim, hidden), nn.Identity(), nn.Linear(hidden, dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net[2](self.net[0](x))


class Gate(nn.Module):
    def __init__(self, dim: int, experts: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(experts, dim))


class MoE(nn.Module):
    """Routed experts (softmax over the gate logits, top-k per token) plus a shared expert every token goes through."""

    def __init__(self, dim: int, hidden: int, experts: int, top_k: int, renorm: bool):
        super().__init__()
        self.experts = nn.ModuleList([Expert(dim, hidden) for _ in range(experts)])
        self.gate = Gate(dim, experts)
        self.shared_experts = Expert(dim, hidden)
        self.top_k, self.renorm = top_k, renorm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        scores = F.linear(flat.float(), self.gate.weight.float()).softmax(dim=-1)
        weight, idx = torch.topk(scores, self.top_k, dim=-1)
        if self.renorm:
            weight = weight / weight.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            rows, slot = torch.nonzero(idx == e, as_tuple=True)
            if rows.numel():
                out.index_add_(0, rows, (expert(flat[rows]).float() * weight[rows, slot, None]).to(flat.dtype))
        return (out + self.shared_experts(flat)).reshape(shape)


class Block(nn.Module):
    def __init__(self, cfg: DiTConfig, index: int):
        super().__init__()
        d = cfg.hidden
        self.conv = cfg.conv
        self.norm1 = nn.LayerNorm(d, eps=EPS)
        self.attn1 = Attention(d, cfg.heads, cfg.conv)
        self.norm2 = nn.LayerNorm(d, eps=EPS)
        self.attn2 = Attention(d, cfg.heads, cfg.conv, cfg.context)
        self.norm3 = nn.LayerNorm(d, eps=EPS)
        if index in cfg.moe_layers:
            self.moe = MoE(d, cfg.expert_hidden, cfg.num_experts, cfg.top_k, cfg.conv.moe_renorm)
        else:
            self.mlp = MLP(d, cfg.mlp_hidden)
        if index in cfg.skip_layers:
            self.skip_norm = nn.LayerNorm(d, eps=EPS)
            self.skip_linear = nn.Linear(2 * d, d)

    def forward(self, x: torch.Tensor, context: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        if skip is not None:
            cat = torch.cat([skip, x] if self.conv.skip_first else [x, skip], dim=-1)
            x = self.skip_norm(self.skip_linear(cat))
        x = x + self.attn1(self.norm1(x))
        cross_norm, ff_norm = (self.norm2, self.norm3) if self.conv.norm2_cross else (self.norm3, self.norm2)
        x = x + self.attn2(cross_norm(x), context)
        ff = self.moe if hasattr(self, "moe") else self.mlp
        return x + ff(ff_norm(x))


class TimeEmbedder(nn.Module):
    """Sinusoidal features of width `hidden` (max period 10000) through Linear-GELU-Linear."""

    def __init__(self, hidden: int, inner: int, conv):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(hidden, inner), nn.GELU(), nn.Linear(inner, hidden))
        self.hidden, self.conv = hidden, conv

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.hidden // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = (t.float() * self.conv.time_scale)[:, None] * freqs[None]
        sin, cos = torch.sin(args), torch.cos(args)
        emb = torch.cat([sin, cos] if self.conv.sin_first else [cos, sin], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class FinalLayer(nn.Module):
    def __init__(self, hidden: int, out: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden, eps=EPS)
        self.linear = nn.Linear(hidden, out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.norm_final(x))


class ShapeDiT(nn.Module):
    """`forward(x [B, N, C], t [B] in 0..1, context [B, L, Cc]) -> velocity [B, N, C]`."""

    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.cfg = cfg
        self.x_embedder = nn.Linear(cfg.in_channels, cfg.hidden)
        self.t_embedder = TimeEmbedder(cfg.hidden, cfg.time_hidden, cfg.conv)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.depth)])
        self.final_layer = FinalLayer(cfg.hidden, cfg.in_channels)
        # Long skips: the n skip-fused blocks take, last to first, the outputs of the first n blocks.
        n = len(cfg.skip_layers)
        self._sources = dict(zip(cfg.skip_layers, reversed(range(n)), strict=True))

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        dtype = self.x_embedder.weight.dtype
        h = self.x_embedder(x.to(dtype))
        h = torch.cat([self.t_embedder(t)[:, None].to(dtype), h], dim=1)
        context = context.to(dtype)
        kept: dict[int, torch.Tensor] = {}
        wanted = set(self._sources.values())
        for i, block in enumerate(self.blocks):
            h = block(h, context, kept.pop(self._sources[i]) if i in self._sources else None)
            if i in wanted:
                kept[i] = h
        return self.final_layer(h)[:, 1:]
