# SPDX-License-Identifier: Apache-2.0
# Adapted from latrixlabs/obs-splat (Apache-2.0); see SOURCE.md.
"""N-source set fusion, from `obssplat/models/fusion.py`.

Per source the normalised splat map and its log-coverage are pixel-unshuffled x4 to LR tokens with the temporal distance |dt|; a shared
1x1 MLP gives an embedding and logits (one for the tokens, 16 sub-pixel ones for the RGB base at HR). Reductions over the sources:
softmax-weighted sum, mean, variance and maximum of the embeddings (4 · embed channels for the decoder); the RGB base is the sub-pixel
softmax-weighted sum of the sources' RGB. Symmetric in the sources.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

LOG_COVERAGE_RANGE = (-10.0, 5.0)


def source_tokens(maps: torch.Tensor, log_coverage: torch.Tensor, dt: torch.Tensor, scale: int, coverage: bool) -> torch.Tensor:
    """`[B·N, s²·(C_x [+ 1]) + 1, H, W]`."""
    b, n = maps.shape[:2]
    x = torch.cat([maps, log_coverage.clamp(*LOG_COVERAGE_RANGE)], dim=2) if coverage else maps
    tokens = F.pixel_unshuffle(x.flatten(0, 1), scale)
    dt_map = dt.reshape(b * n, 1, 1, 1).to(tokens.dtype).expand(-1, 1, *tokens.shape[2:])
    return torch.cat([tokens, dt_map], dim=1)


class SetFusion(nn.Module):
    def __init__(self, map_ch: int, embed: int = 64, scale: int = 4, rgb_slice: slice | None = None, coverage: bool = True):
        super().__init__()
        self.scale, self.embed_ch, self.coverage = scale, embed, coverage
        self.rgb_slice = rgb_slice if rgb_slice is not None else slice(map_ch - 3, map_ch)
        token_ch = scale * scale * (map_ch + int(coverage)) + 1
        self.embed = nn.Sequential(nn.Conv2d(token_ch, embed, 1), nn.LeakyReLU(0.1), nn.Conv2d(embed, embed, 1))
        self.logits = nn.Conv2d(embed, 1 + scale * scale, 1)

    @property
    def out_channels(self) -> int:
        return 4 * self.embed_ch

    def forward(self, maps: torch.Tensor, log_coverage: torch.Tensor, dt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`maps [B, N, C_x, 4H, 4W]`, `log_coverage [B, N, 1, 4H, 4W]`, `dt [B, N]` -> (tokens `[B, 4·embed, H, W]`, RGB base
        `[B, 3, 4H, 4W]` in FP32)."""
        e = self.embed(source_tokens(maps, log_coverage, dt, self.scale, self.coverage))
        rgb = maps[:, :, self.rgb_slice]
        b, n = rgb.shape[:2]
        acc = torch.float64 if rgb.dtype == torch.float64 else torch.float32
        logits = self.logits(e).to(acc)
        e = e.unflatten(0, (b, n))
        with torch.autocast(rgb.device.type, enabled=False):
            token_w = logits[:, :1].unflatten(0, (b, n)).softmax(dim=1)
            ef = e.to(acc)
            mean = ef.mean(1)
            var = (ef - mean.unsqueeze(1)).square().mean(1)
            fused = torch.cat([(token_w * ef).sum(1), mean, var, ef.amax(1)], dim=1)
            hr_w = F.pixel_shuffle(logits[:, 1:], self.scale).unflatten(0, (b, n)).softmax(dim=1)
            base = (hr_w * rgb.to(acc)).sum(1)
        return fused.to(e.dtype), base
