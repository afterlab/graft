# SPDX-License-Identifier: Apache-2.0
# Adapted from latrixlabs/obs-splat (Apache-2.0); see SOURCE.md.
"""S2D decoder with FiLM, from `obssplat/models/decoders/s2d.py`.

On the LR token grid: a 1x1 conv to `width` channels, `blocks` 3x3 residual blocks modulated by tau (FiLM: gamma and beta from an MLP
of a sinusoidal tau embedding, plus the exposure of the target's keyframes), a 3x3 head to 3·s² channels and a pixel-shuffle: the RGB
residual in FP32.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def tau_embedding(tau: torch.Tensor, dim: int = 16) -> torch.Tensor:
    freqs = torch.exp(torch.arange(dim // 2, device=tau.device, dtype=torch.float32) * (math.log(64.0) / (dim // 2)))
    angles = tau.float().view(-1, 1) * freqs * math.pi
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class FiLMResBlock(nn.Module):
    def __init__(self, width: int, cond: int):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=1)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1)
        self.film = nn.Linear(cond, 2 * width)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(cond).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        h = self.conv1(x) * (1 + gamma) + beta
        return x + self.conv2(F.relu(h))


class S2DDecoder(nn.Module):
    def __init__(self, in_ch: int, width: int = 192, blocks: int = 6, scale: int = 4, cond: int = 64, exposure_dim: int = 0):
        super().__init__()
        self.scale = scale
        self.inp = nn.Conv2d(in_ch, width, 1)
        self.tau_mlp = nn.Sequential(nn.Linear(16, cond), nn.SiLU(), nn.Linear(cond, cond))
        self.exposure_mlp = nn.Sequential(nn.Linear(exposure_dim, cond), nn.SiLU(), nn.Linear(cond, cond)) if exposure_dim else None
        self.blocks = nn.ModuleList(FiLMResBlock(width, cond) for _ in range(blocks))
        self.head = nn.Conv2d(width, 3 * scale * scale, 3, padding=1)

    def forward(self, tokens: torch.Tensor, tau: torch.Tensor, return_features: bool = False, exposure: torch.Tensor | None = None):
        """`tokens [N, in_ch, H, W]`, `tau [N]` -> RGB residual `[N, 3, sH, sW]` (FP32) (and the last features for the scale head)."""
        x = self.inp(tokens)
        cond = self.tau_mlp(tau_embedding(tau).to(tokens.dtype))
        if self.exposure_mlp is not None:
            if exposure is None:
                raise ValueError("this decoder takes the targets' exposure")
            cond = cond + self.exposure_mlp(exposure.to(tokens.dtype))
        for block in self.blocks:
            x = block(x, cond)
        residual = F.pixel_shuffle(self.head(x).contiguous(), self.scale).float()
        return (residual, x) if return_features else residual
