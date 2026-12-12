"""IP-Adapter image projection models, in the key layout of the reference releases (so their weights load as they are).

- `ImageProj` (base adapters): the CLIP image embedding (projected, e.g. 1024 for ViT-H) -> `tokens` x
  `cross_dim` through one linear layer and a LayerNorm (4 tokens for the SDXL base release).
- `Resampler` (plus and plus-face adapters): a Perceiver-style resampler from the encoder's penultimate hidden
  states (`[B, 257, 1280]` for ViT-H) to `num_queries` learned latent queries (16), `depth` blocks of attention
  (queries attend to the image tokens and themselves) and a feed-forward, then `proj_out` + `norm_out` to the
  UNet's cross-attention width (2048). Head width 64 as in the releases; every other size comes from the file.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

HEAD_DIM = 64


class ImageProj(nn.Module):
    def __init__(self, embed_dim: int, cross_dim: int, tokens: int):
        super().__init__()
        self.tokens, self.cross_dim = tokens, cross_dim
        self.proj = nn.Linear(embed_dim, tokens * cross_dim)
        self.norm = nn.LayerNorm(cross_dim)

    def forward(self, embeds: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(embeds).reshape(-1, self.tokens, self.cross_dim))


def _heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    b, n, _ = x.shape
    return x.view(b, n, heads, -1).transpose(1, 2)


class PerceiverAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int = HEAD_DIM):
        super().__init__()
        self.heads, self.dim_head = heads, dim_head
        inner = heads * dim_head
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_kv = nn.Linear(dim, inner * 2, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)

    def forward(self, x: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        x, latents = self.norm1(x), self.norm2(latents)
        b, n, _ = latents.shape
        q = _heads(self.to_q(latents), self.heads)
        k, v = (_heads(t, self.heads) for t in self.to_kv(torch.cat((x, latents), dim=-2)).chunk(2, dim=-1))
        scale = 1.0 / math.sqrt(math.sqrt(self.dim_head))  # split between q and k for fp16 headroom
        weight = torch.softmax(((q * scale) @ (k * scale).transpose(-2, -1)).float(), dim=-1).to(q.dtype)
        return self.to_out((weight @ v).transpose(1, 2).reshape(b, n, -1))


def _feed_forward(dim: int, inner: int) -> nn.Sequential:
    # indices 0, 1, 3 hold weights (LayerNorm, Linear, GELU, Linear), as the releases store them
    return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, inner, bias=False), nn.GELU(), nn.Linear(inner, dim, bias=False))


class Resampler(nn.Module):
    def __init__(self, dim: int, depth: int, heads: int, num_queries: int, embed_dim: int, output_dim: int, ff_inner: int):
        super().__init__()
        self.latents = nn.Parameter(torch.zeros(1, num_queries, dim))
        self.proj_in = nn.Linear(embed_dim, dim)
        self.proj_out = nn.Linear(dim, output_dim)
        self.norm_out = nn.LayerNorm(output_dim)
        self.layers = nn.ModuleList(nn.ModuleList([PerceiverAttention(dim, heads), _feed_forward(dim, ff_inner)]) for _ in range(depth))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        latents = self.latents.expand(hidden.shape[0], -1, -1)
        x = self.proj_in(hidden)
        for attn, ff in self.layers:
            latents = attn(x, latents) + latents
            latents = ff(latents) + latents
        return self.norm_out(self.proj_out(latents))


def config_from_shapes(shapes: Mapping[str, tuple[int, ...]], kind: str) -> dict[str, Any]:
    """The constructor arguments of a projection model from its tensor shapes (keys without `image_proj.`)."""
    if kind == "base":
        out, embed = shapes["proj.weight"]
        cross = shapes["norm.weight"][0]
        return {"embed_dim": embed, "cross_dim": cross, "tokens": out // cross}
    _, queries, dim = shapes["latents"]
    depth = 1 + max(int(k.split(".")[1]) for k in shapes if k.startswith("layers."))
    return {"dim": dim, "depth": depth, "heads": shapes["layers.0.0.to_q.weight"][0] // HEAD_DIM, "num_queries": queries,
            "embed_dim": shapes["proj_in.weight"][1], "output_dim": shapes["proj_out.weight"][0],
            "ff_inner": shapes["layers.0.1.1.weight"][0]}


def build(kind: str, config: Mapping[str, Any]) -> nn.Module:
    return ImageProj(**config) if kind == "base" else Resampler(**config)
