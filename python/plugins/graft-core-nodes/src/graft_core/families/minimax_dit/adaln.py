"""Timestep modulation of the MiniMax DiT (H3 and H3-Image), in both published layouts.

Full layout (the official release, MiniMax's names): `time_embedder.proj_in` [5376, 256] and `proj_out` [2688, 5376]
(F32) turn the 256-wide sinusoid of the timestep into `temb`; every block's `adaln_proj.linear` [96768, 2688] and the
final layer's `final_layer.adaln_proj.linear` [10752, 2688] read `silu(temb)`. The six block parameters (shift, scale,
gate for attention, then for the MLP) come per (timestep, modality): the 96,768 rows are 3 modalities (0 video,
1 text, 2 audio) x 6 x 5376, and a row of the packed sequence picks `timestep_index * 3 + modality`. The final layer
gives shift then scale, per timestep only (diffusers' MiniMaxH3AdaLayerNormModulation / MiniMaxH3AdaLayerNormOut).

Pruned layout (the community quantised files): the time embedder is gone and one table `adaln_t_table` [1025, 8] (F32)
takes its place; every projection is [out, 8]. Every projection is linear in `silu(temb(t))` and `temb` depends on the
timestep alone, so the whole family of modulation vectors over t is the image of one curve in the 2688-wide feature
space; the pruned files store that curve sampled at 1025 points in a rank-8 basis (the table) and each projection
multiplied into the basis. The rule used here (settled from the diffusers code, docs/families/minimax-h3.md):

- the timestep is diffusers' `t = 1 - sigma` in [0, 1] (1 = clean), the value the full layout's sinusoid reads;
- the table is sampled uniformly over [0, 1], row i at t = i / 1024 (1025 points, both ends included);
- off-grid timesteps are linearly interpolated between the two neighbouring rows (t clamped to [0, 1]);
- the table row replaces `silu(temb)` (the activation is inside the table): `params = W8 @ row + bias`.

Both layouts go through the same `AdaLNProjection`; `TimestepFeatures` gives its input for a list of timesteps.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

MODALITIES = 3  # rows of the packed sequence: 0 video, 1 text, 2 audio
BLOCK_PARAMS = 6  # shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
FREQ_DIM = 256
TABLE_POINTS = 1025
TABLE_KEY = "adaln_t_table"
EMBED_KEYS = ("time_embedder.proj_in.weight", "time_embedder.proj_in.bias", "time_embedder.proj_out.weight", "time_embedder.proj_out.bias")


def sinusoid(t: torch.Tensor, dim: int = FREQ_DIM, max_period: float = 10000.0) -> torch.Tensor:
    """diffusers' Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=0): [cos, sin] of t * 10000^(-k/half), float32."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t.to(torch.float32).reshape(-1, 1) * freqs[None]
    return torch.cat([args.cos(), args.sin()], dim=-1)


def table_rows(table: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """The pruned table at timesteps `t` (t = 1 - sigma in [0, 1]): row i is t = i / (points - 1), linear in between."""
    tab = table.to(torch.float32)
    n = tab.shape[0] - 1
    pos = t.to(device=tab.device, dtype=torch.float32).reshape(-1).clamp(0.0, 1.0) * n
    lo = pos.floor().long().clamp(0, n - 1)
    frac = (pos - lo.to(torch.float32)).unsqueeze(-1)
    return torch.lerp(tab[lo], tab[lo + 1], frac)


class TimeEmbedder(nn.Module):
    """The full layout's timestep MLP (`time_embedder.proj_in`, SiLU, `proj_out`), float32 as in the release."""

    def __init__(self, freq_dim: int = FREQ_DIM, hidden: int = 5376, out: int = 2688):
        super().__init__()
        self.proj_in = nn.Linear(freq_dim, hidden)
        self.proj_out = nn.Linear(hidden, out)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        x = sinusoid(t, self.proj_in.in_features).to(device=self.proj_in.weight.device, dtype=self.proj_in.weight.dtype)
        return self.proj_out(nn.functional.silu(self.proj_in(x)))


class TimestepFeatures(nn.Module):
    """What every AdaLN projection reads for a list of timesteps (t = 1 - sigma): `silu(temb)` [N, 2688] in the full
    layout, the interpolated table rows [N, 8] in the pruned one. Always float32."""

    def __init__(self, *, pruned: bool, width: int, points: int = TABLE_POINTS, freq_dim: int = FREQ_DIM, hidden: int = 5376):
        super().__init__()
        self.pruned = pruned
        self.width = width
        if pruned:
            self.register_buffer("table", torch.zeros(points, width, dtype=torch.float32))
            self.time_embedder = None
        else:
            self.table = None
            self.time_embedder = TimeEmbedder(freq_dim, hidden, width)

    @classmethod
    def from_state(cls, state: dict[str, Any], prefix: str = "") -> TimestepFeatures:
        """The layout of a state dict (or header) by its keys: `adaln_t_table` = pruned, the time embedder = full."""
        if prefix + TABLE_KEY in state:
            shape = tuple(state[prefix + TABLE_KEY].shape)
            return cls(pruned=True, width=shape[1], points=shape[0])
        if all(prefix + k in state for k in EMBED_KEYS):
            hidden, freq = tuple(state[prefix + EMBED_KEYS[0]].shape)
            return cls(pruned=False, width=tuple(state[prefix + EMBED_KEYS[2]].shape)[0], freq_dim=freq, hidden=hidden)
        raise KeyError(f"neither {TABLE_KEY} nor time_embedder.proj_in/proj_out in the MiniMax DiT state")

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if self.pruned:
            return table_rows(self.table, t)
        return nn.functional.silu(self.time_embedder(t).to(torch.float32))


class AdaLNProjection(nn.Module):
    """`adaln_proj.linear`: features [N, F] -> [N, out]. The full layout computes at the weight's dtype after casting the
    float32 activation down (as the reference does); the pruned one at float32 (8 inputs: the cost is nothing and an
    F16 product of table rows would round every block's parameters the same way)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        w, b = self.linear.weight, self.linear.bias
        if self.linear.in_features <= 64:
            x = features.to(device=w.device, dtype=torch.float32)
            return nn.functional.linear(x, w.to(torch.float32), None if b is None else b.to(torch.float32))
        return self.linear(features.to(device=w.device, dtype=w.dtype))


def block_params(proj: AdaLNProjection, features: torch.Tensor, hidden: int) -> tuple[torch.Tensor, ...]:
    """The six block parameters, each [N * 3, hidden], row `timestep_index * 3 + modality`."""
    return proj(features).reshape(-1, BLOCK_PARAMS * hidden).chunk(BLOCK_PARAMS, dim=-1)


def final_params(proj: AdaLNProjection, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The final layer's shift and scale, each [N, hidden] (per timestep)."""
    shift, scale = proj(features).chunk(2, dim=-1)
    return shift, scale


def row_index(timestep_indices: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
    """Row of the block parameters for each sequence row."""
    return timestep_indices * MODALITIES + modality
