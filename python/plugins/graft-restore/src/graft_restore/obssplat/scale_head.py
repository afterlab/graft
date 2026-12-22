# SPDX-License-Identifier: Apache-2.0
# Adapted from latrixlabs/obs-splat (Apache-2.0); see SOURCE.md.
"""Learned continuous scale head for s > 4, from `obssplat/models/decoders/scale_head.py`.

The core grid is x4. For s > 4 the x4 frame is resized bicubically to s and a light local-implicit head (LIIF-style) adds a residual:
each output pixel takes the decoder feature of its nearest LR token (after a 1x1 projection), its offset from that token's centre (LR px)
and the cell size 1/s, through a small MLP. FP32.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

STRIP_BYTES = 64 << 20  # MLP scratch per row strip of a large output (no gradient)


class ScaleHead(nn.Module):
    def __init__(self, feat_ch: int, hidden: int = 64):
        super().__init__()
        self.proj = nn.Conv2d(feat_ch, hidden, 1)
        self.pos = nn.Linear(3, hidden)  # (dx, dy, cell)
        self.mlp = nn.Sequential(nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))

    def forward(self, features: torch.Tensor, core: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """`features [N, C, H, W]` (LR tokens), `core [N, 3, 4H, 4W]` (the x4 frame) -> `[N, 3, sH, sW]` FP32."""
        h, w = features.shape[-2:]
        out_h, out_w = size
        up = F.interpolate(core.float(), size=size, mode="bicubic", align_corners=False)
        ys = (torch.arange(out_h, device=core.device, dtype=torch.float32) + 0.5) * h / out_h - 0.5
        xs = (torch.arange(out_w, device=core.device, dtype=torch.float32) + 0.5) * w / out_w - 0.5
        iy, ix = ys.round().clamp(0, h - 1), xs.round().clamp(0, w - 1)
        dy, dx = ys - iy, xs - ix
        iy, ix = iy.long(), ix.long()
        f = self.proj(features)  # [N, hidden, H, W]
        cell = h / out_h
        if torch.is_grad_enabled() or features.shape[0] * out_h * out_w <= 131072:
            rel = torch.stack([dx[None, :].expand(out_h, -1), dy[:, None].expand(-1, out_w),
                               torch.full((out_h, out_w), cell, device=core.device)], dim=-1)
            hidden = f[:, :, iy][:, :, :, ix].permute(0, 2, 3, 1) + self.pos(rel.to(f.dtype))
            return up + self.mlp(hidden).permute(0, 3, 1, 2).float()
        # row strips per item: the same values with bounded [N, hidden, sH, sW] scratch
        rows = max(16, min(out_h, max(out_w, STRIP_BYTES // max(f.shape[1] * 8, 1)) // max(out_w, 1)))
        out = up.clone()
        for b in range(features.shape[0]):
            fb = f[b:b + 1]
            for y0 in range(0, out_h, rows):
                y1 = min(out_h, y0 + rows)
                n = y1 - y0
                rel = torch.stack([dx[None, :].expand(n, -1), dy[y0:y1, None].expand(-1, out_w),
                                   torch.full((n, out_w), cell, device=core.device, dtype=torch.float32)], dim=-1)
                hidden = fb[:, :, iy[y0:y1]][:, :, :, ix].permute(0, 2, 3, 1) + self.pos(rel.to(fb.dtype))
                out[b:b + 1, :, y0:y1] += self.mlp(hidden).permute(0, 3, 1, 2).float()
        return out
