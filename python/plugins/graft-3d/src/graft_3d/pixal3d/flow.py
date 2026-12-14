"""Pixal3D flow transformers: the TRELLIS.2 flows (graft_3d.trellis2.flow) with the release's projection attention
(ported from TencentARC/Pixal3D `modules/attention/proj_attention.py`, `modules/sparse/attention/proj_attention.py` and the
`image_attn_mode = "proj"` paths of `models/{sparse_structure_flow,structured_latent_flow}.py`, MIT; see SOURCE.md).

In every block the image cross-attention becomes `cross_attn_block(x, global tokens) + proj_linear(projected features)`:
the global context is DINOv3's class and register tokens, the projected one the features back-projected onto each token's
voxel (one row per token, in the token order). Everything else is the TRELLIS.2 block, so the parameter names are the
release's (`blocks.N.cross_attn.cross_attn_block.*`, `blocks.N.cross_attn.proj_linear.*`).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from graft_3d.trellis2.blocks import rope_phases
from graft_3d.trellis2.flow import FlowConfig, FlowTransformer, SLatFlow, SparseStructureFlow


class ProjContext:
    """The image context of one stage: `tokens [B, Lg, C]` (global) and `proj [B, L, P]` (one row per model token)."""

    def __init__(self, tokens: torch.Tensor, proj: torch.Tensor):
        self.tokens, self.proj = tokens, proj

    def to(self, *args, **kwargs) -> "ProjContext":
        return ProjContext(self.tokens.to(*args, **kwargs), self.proj.to(*args, **kwargs))

    def zeros(self) -> "ProjContext":
        """The negative of classifier-free guidance (the release zeroes both parts)."""
        return ProjContext(torch.zeros_like(self.tokens), torch.zeros_like(self.proj))


class ProjAttention(nn.Module):
    def __init__(self, cross_attn_block: nn.Module, channels: int, proj_in: int):
        super().__init__()
        self.cross_attn_block = cross_attn_block
        self.proj_linear = nn.Linear(proj_in, channels)

    def forward(self, x: torch.Tensor, context: ProjContext) -> torch.Tensor:
        return self.proj_linear(context.proj) + self.cross_attn_block(x, context.tokens)


class ProjSLatFlow(SLatFlow):
    """`forward(feats [N, in - k], coords [N, 4], t [B], ctx, concat [N, k]?)`: `ctx.proj` is `[N, P]`, row-aligned with
    `feats`; each batch index of `coords` is one sample."""

    def forward(self, feats: torch.Tensor, coords: torch.Tensor, t: torch.Tensor, cond: ProjContext, concat: torch.Tensor | None = None) -> torch.Tensor:
        if concat is not None:
            feats = torch.cat([feats, concat.to(feats.dtype)], dim=-1)
        if feats.shape[-1] != self.in_channels:
            raise ValueError(f"structured-latent flow: {feats.shape[-1]} input channels, expected {self.in_channels}")
        out = torch.empty(feats.shape[0], self.out_channels, dtype=feats.dtype, device=feats.device)
        batch = coords[:, 0].long()
        for i in range(int(t.shape[0])):
            rows = torch.nonzero(batch == i).squeeze(1)
            if rows.numel() == 0:
                continue
            phases = rope_phases(coords[rows, 1:], self.head_dim, self.cfg.rope_freq)
            ctx = ProjContext(cond.tokens[i : i + 1], cond.proj[rows][None])
            out[rows] = self.tokens(feats[rows][None], t[i : i + 1], ctx, phases, f"pixal3d.{self.cfg.stage}")[0]
        return out


class ProjSparseStructureFlow(SparseStructureFlow):
    """`forward(x [B, 8, R, R, R], t [B], ctx)` with `ctx.proj [B, R^3, P]` in x, y, z cell order."""


def build(cfg: FlowConfig, proj_in: int, dtype: torch.dtype = torch.float32) -> FlowTransformer:
    model = (ProjSparseStructureFlow if cfg.stage == "ss_flow" else ProjSLatFlow)(cfg, dtype)
    for block in model.blocks:
        block.cross_attn = ProjAttention(block.cross_attn, cfg.model_channels, proj_in)
    return model
