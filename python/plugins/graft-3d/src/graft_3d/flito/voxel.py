# Adapted from OzzyGT/flito_custom_blocks (Copyright 2026 The HuggingFace Team, Apache-2.0), voxel_decoder_flito.py; see SOURCE.md.
"""The LiTo voxel decoder: the latent tokens to the 16^3 sparse-structure latent that the occupancy decoder (TRELLIS's sparse-structure
decoder) turns into a 64^3 occupancy grid. A learned 16^3 grid of queries, plus Fourier features of the cell centres, reads the tokens
through a perceiver. FLiTo has two of them: one for the Gaussians' voxels and one fine-tuned on mesh occupancy.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from graft_3d.flito.layers import Fourier, GeluMLP, PerceiverAttention


@dataclass(frozen=True)
class VoxelConfig:
    latent_channels: int = 32
    hidden_dim: int = 512
    inner_dim: int = 1024
    num_layers: int = 4
    num_attention_heads: int = 8
    num_self_attention: int = 2
    mlp_ratio: int = 4
    resolution: int = 16
    out_channels: int = 8

    def to_json(self) -> dict:
        return asdict(self)


class PerceiverBlock(nn.Module):
    """Cross-attention from the queries to the tokens, then self-attention layers among the queries."""

    def __init__(self, dim: int, inner: int, heads: int, layers: int, mlp_ratio: int):
        super().__init__()
        self.cross_attn = PerceiverAttention(dim, inner, heads, context_dim=dim)
        self.cross_norm = nn.LayerNorm(dim, eps=1e-6)
        self.cross_ff = GeluMLP(dim, dim * mlp_ratio)
        self.norms1 = nn.ModuleList([nn.LayerNorm(dim, eps=1e-6) for _ in range(layers)])
        self.attns = nn.ModuleList([PerceiverAttention(dim, inner, heads) for _ in range(layers)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(dim, eps=1e-6) for _ in range(layers)])
        self.ffs = nn.ModuleList([GeluMLP(dim, dim * mlp_ratio) for _ in range(layers)])

    def forward(self, queries: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        queries = queries + self.cross_attn(queries, tokens)
        queries = queries + self.cross_ff(self.cross_norm(queries))
        for norm1, attn, norm2, ff in zip(self.norms1, self.attns, self.norms2, self.ffs):
            queries = queries + attn(norm1(queries))
            queries = queries + ff(norm2(queries))
        return queries


class VoxelDecoder(nn.Module):
    def __init__(self, cfg: VoxelConfig):
        super().__init__()
        self.cfg = cfg
        r, d = cfg.resolution, cfg.hidden_dim
        self.proj_in = nn.Linear(cfg.latent_channels, d)
        self.query_embed = nn.Parameter(torch.zeros(r, r, r, d))
        self.pos_embed = Fourier(d // 4, 0, math.log2(r) + 1, include_input=True)
        self.pos_proj = nn.Linear(self.pos_embed.out_dim, d)
        self.blocks = nn.ModuleList([PerceiverBlock(d, cfg.inner_dim, cfg.num_attention_heads, cfg.num_self_attention, cfg.mlp_ratio)
                                     for _ in range(cfg.num_layers)])
        self.norm_out = nn.LayerNorm(d, eps=1e-6)
        self.proj_out = nn.Linear(d, cfg.out_channels)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Unnormalised latent tokens `[B, N, C]` -> `[B, out_channels, r, r, r]`, axes (z, y, x)."""
        b, r, d = latents.shape[0], self.cfg.resolution, self.cfg.hidden_dim
        dtype = self.proj_in.weight.dtype
        tokens = self.proj_in(latents.to(dtype))
        centres = (torch.arange(r, device=latents.device, dtype=torch.float32) + 0.5) * (2.0 / r) - 1
        grid = torch.stack(torch.meshgrid(centres, centres, centres, indexing="ij"), dim=-1)
        queries = self.query_embed + self.pos_proj(self.pos_embed(grid).to(dtype))
        queries = queries.reshape(1, r**3, d).expand(b, -1, -1)
        for block in self.blocks:
            queries = block(queries, tokens)
        out = self.proj_out(self.norm_out(queries))
        return out.reshape(b, r, r, r, -1).permute(0, 4, 1, 2, 3)
