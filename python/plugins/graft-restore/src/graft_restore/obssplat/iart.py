# SPDX-License-Identifier: Apache-2.0
# Adapted from latrixlabs/obs-splat (Apache-2.0); see SOURCE.md.
"""IART-style implicit alignment (Xu et al., CVPR 2024), from `obssplat/models/encoders/iart_align.py`.

Replaces bilinear warping of features `y` towards a target frame: for every target pixel u with flow f(u) the integer part of
u + f(u) picks a window x window patch of y (clamped at the border); the query is the target feature x(u) with a sine encoding of the
fractional offset, keys / values are the patch features with an encoding of their position in the patch; one multi-head
cross-attention over the patch gives the aligned feature. Positions are FP32; tensors channels-last.
"""

from __future__ import annotations

import math

import torch
from torch import nn

ROW_PIXELS = 32768  # pixels of one row strip when a large input is aligned in strips (no gradient)


def sine_encoding(points: torch.Tensor, num_feats: int, window: int, temperature: float = 10000.0) -> torch.Tensor:
    """IART's point encoding: `points [..., 2]` (y, x) in window units -> `[..., 2 * num_feats]`."""
    scale = 2 * math.pi / (window + 1e-6)
    dim_t = torch.arange(num_feats, device=points.device, dtype=torch.float32)
    dim_t = temperature ** (2 * torch.div(dim_t, 2, rounding_mode="trunc") / num_feats)
    out = []
    for axis in (0, 1):  # y then x, as IART
        pos = points[..., axis:axis + 1].float() * scale / dim_t
        out.append(torch.stack([pos[..., 0::2].sin(), pos[..., 1::2].cos()], dim=-1).flatten(-2))
    return torch.cat(out, dim=-1)


class ImplicitWarp(nn.Module):
    """Aligns `y [N, H, W, C]` to the target frame with features `x [N, H, W, C]` along `flow [N, H, W, 2]` (x, y; target -> source,
    LR px). Returns `[N, H, W, C]`."""

    def __init__(self, dim: int, heads: int, pe_dim: int = 32, window: int = 2):
        super().__init__()
        if dim % heads or pe_dim % 4:
            raise ValueError(f"dim {dim} must divide into {heads} heads and pe_dim {pe_dim} by 4")
        self.dim, self.heads, self.pe_dim, self.window = dim, heads, pe_dim, window
        self.q = nn.Linear(dim + pe_dim, dim)
        self.k = nn.Linear(dim + pe_dim, dim)
        self.v = nn.Linear(dim + pe_dim, dim)
        offsets = torch.stack(torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij"), dim=-1).reshape(-1, 2)
        self.register_buffer("offsets", offsets, persistent=False)
        self.register_buffer("patch_encoding", sine_encoding(offsets.float(), pe_dim // 2, window), persistent=False)

    def _rows(self, y_flat: torch.Tensor, x: torch.Tensor, flow: torch.Tensor, y0: int, h: int, w: int) -> torch.Tensor:
        """The aligned rows [y0, y0 + rows) of the targets `x [n, rows, W, C]` (`flow` of those rows) from `y_flat [n, H·W, C]`."""
        n, rows, _, c = x.shape
        taps = self.window**2
        with torch.autocast(x.device.type, enabled=False):
            flow = flow.float()
            ys, xs = torch.meshgrid(torch.arange(y0, y0 + rows, device=x.device, dtype=torch.float32),
                                    torch.arange(w, device=x.device, dtype=torch.float32), indexing="ij")
            pos = torch.stack([ys + flow[..., 1], xs + flow[..., 0]], dim=-1)  # (y, x)
            base = pos.floor()
            frac = pos - base
            idx = base.long().unsqueeze(-2) + self.offsets  # [n, rows, W, taps, 2]
            iy, ix = idx[..., 0].clamp(0, h - 1), idx[..., 1].clamp(0, w - 1)
            frac_encoding = sine_encoding(frac, self.pe_dim // 2, self.window)
        flat = (iy * w + ix).reshape(n, rows * w * taps, 1).expand(-1, -1, c)
        patch = y_flat.gather(1, flat).view(n, rows, w, taps, c)
        patch_enc = self.patch_encoding.to(y_flat.dtype).expand(n, rows, w, taps, self.pe_dim)
        keys_in = torch.cat([patch, patch_enc], dim=-1)
        query = self.q(torch.cat([x, frac_encoding.to(x.dtype)], dim=-1))
        key, value = self.k(keys_in), self.v(keys_in)
        d = c // self.heads
        query = query.view(n, rows, w, 1, self.heads, d)
        key = key.view(n, rows, w, taps, self.heads, d)
        value = value.view(n, rows, w, taps, self.heads, d)
        # one query and `taps` keys per pixel and head: an elementwise softmax attention
        attn = ((query * key).sum(-1) * d**-0.5).float().softmax(dim=3).to(value.dtype)
        return (attn.unsqueeze(-1) * value).sum(3).reshape(n, rows, w, c)

    def forward(self, y: torch.Tensor, x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        n, h, w, c = y.shape
        y_flat = y.reshape(n, h * w, c)
        if torch.is_grad_enabled() or n * h * w <= 65536:
            return self._rows(y_flat, x, flow, 0, h, w)
        # large inputs: row strips per item (the same values, bounded [n, rows, W, taps, C] scratch)
        rows = max(16, min(h, ROW_PIXELS // max(w, 1)))
        out = x.new_empty((n, h, w, c))
        for b in range(n):
            for y0 in range(0, h, rows):
                y1 = min(h, y0 + rows)
                out[b:b + 1, y0:y1] = self._rows(y_flat[b:b + 1], x[b:b + 1, y0:y1], flow[b:b + 1, y0:y1], y0, h, w)
        return out
