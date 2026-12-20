"""TRELLIS.2 flow transformers (ported from microsoft/TRELLIS.2 `models/sparse_structure_flow.py` and
`models/structured_latent_flow.py`, MIT; see SOURCE.md).

`SparseStructureFlow` denoises the dense `[B, 8, R, R, R]` sparse-structure latent (R = 16 in the release); `SLatFlow`
denoises features on occupied voxels (`feats [N, C]`, `coords [N, 4]` = batch, x, y, z), optionally concatenated with a
conditioning latent (the texture flow takes the normalised shape latent). Both are one `FlowTransformer`: timestep
embedder, shared adaLN modulation, input layer, cross-attention blocks with 3-D rotary positions, final layer norm and
output layer. The blocks run in the compute dtype (bf16 in the release); the embedder, input and output layers stay float32,
as in the release.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_3d.trellis2.blocks import ModulatedCrossBlock, TimestepEmbedder, rope_phases
from graft_core.toolkit.sampling import PatchContext, run_blocks


@dataclass(frozen=True)
class FlowConfig:
    stage: str  # ss_flow | shape_flow | tex_flow
    in_channels: int
    out_channels: int
    model_channels: int
    cond_channels: int
    num_blocks: int
    num_heads: int
    mlp_hidden: int
    share_mod: bool = True
    qk_rms_norm: bool = True
    qk_rms_norm_cross: bool = True
    resolution: int = 16  # the sparse-structure latent grid (ss_flow only)
    rope_freq: tuple[float, float] = (1.0, 10000.0)

    def to_json(self) -> dict:
        return {**asdict(self), "rope_freq": list(self.rope_freq)}

    @classmethod
    def from_json(cls, raw: dict) -> "FlowConfig":
        return cls(**{**raw, "rope_freq": tuple(raw.get("rope_freq", (1.0, 10000.0)))})


class FlowTransformer(nn.Module):
    def __init__(self, cfg: FlowConfig, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.cfg, self.dtype = cfg, dtype
        c = cfg.model_channels
        self.in_channels, self.out_channels = cfg.in_channels, cfg.out_channels
        self.t_embedder = TimestepEmbedder(c)
        if cfg.share_mod:
            self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(c, 6 * c))
        self.input_layer = nn.Linear(cfg.in_channels, c)
        self.blocks = nn.ModuleList([ModulatedCrossBlock(c, cfg.cond_channels, cfg.num_heads, cfg.mlp_hidden, share_mod=cfg.share_mod,
                                                         qk_rms_norm=cfg.qk_rms_norm, qk_rms_norm_cross=cfg.qk_rms_norm_cross)
                                     for _ in range(cfg.num_blocks)])
        self.out_layer = nn.Linear(c, cfg.out_channels)

    @property
    def head_dim(self) -> int:
        return self.cfg.model_channels // self.cfg.num_heads

    def tokens(self, h: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, phases: torch.Tensor | None, name: str) -> torch.Tensor:
        """`h [B, L, in]` (input dtype) -> `[B, L, out]`; `t [B]` model time (0..1000), `cond [B, Lc, Cc]`."""
        in_dtype = h.dtype
        h = self.input_layer(h.to(self.input_layer.weight.dtype))
        t_emb = self.t_embedder(t)
        if self.cfg.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        t_emb, h, cond = t_emb.to(self.dtype), h.to(self.dtype), cond.to(self.dtype)
        h = run_blocks(name, h, PatchContext(t=t), self.blocks, call=lambda block, x, _i: block(x, t_emb, cond, phases))
        h = h.to(in_dtype)
        h = F.layer_norm(h, h.shape[-1:])
        return self.out_layer(h.to(self.out_layer.weight.dtype)).to(in_dtype)


class SparseStructureFlow(FlowTransformer):
    """`forward(x [B, C, R, R, R], t [B], cond [B, L, Cc]) -> [B, C, R, R, R]`."""

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        r = self.cfg.resolution
        if list(x.shape[1:]) != [self.in_channels, r, r, r]:
            raise ValueError(f"sparse-structure flow: input {tuple(x.shape)}, expected [B, {self.in_channels}, {r}, {r}, {r}]")
        grid = torch.stack(torch.meshgrid(*[torch.arange(r, device=x.device)] * 3, indexing="ij"), dim=-1).reshape(-1, 3)
        phases = rope_phases(grid, self.head_dim, self.cfg.rope_freq)
        h = x.reshape(*x.shape[:2], -1).permute(0, 2, 1)
        h = self.tokens(h, t, cond, phases, "trellis2.ss_flow")
        return h.permute(0, 2, 1).reshape(x.shape[0], self.out_channels, r, r, r)


class SLatFlow(FlowTransformer):
    """`forward(feats [N, in - concat], coords [N, 4], t [B], cond [B, L, Cc], concat [N, k]?) -> [N, out]`; each batch
    index of `coords` is one sample (its own sequence)."""

    def forward(self, feats: torch.Tensor, coords: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, concat: torch.Tensor | None = None) -> torch.Tensor:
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
            h = self.tokens(feats[rows][None], t[i : i + 1], cond[i : i + 1], phases, f"trellis2.{self.cfg.stage}")
            out[rows] = h[0]
        return out


def build(cfg: FlowConfig, dtype: torch.dtype = torch.float32) -> FlowTransformer:
    return (SparseStructureFlow if cfg.stage == "ss_flow" else SLatFlow)(cfg, dtype)
