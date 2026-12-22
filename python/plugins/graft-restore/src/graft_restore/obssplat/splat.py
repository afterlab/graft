# SPDX-License-Identifier: Apache-2.0
# Adapted from latrixlabs/obs-splat (Apache-2.0); see SOURCE.md.
"""The splat in strict FP32, from `obssplat/models/splat/reference.py` (the release's PyTorch splat).

For one source with points n at HR positions p_n (HR pixel j has its centre at j; LR pixel i lands at 4i + 1.5 for zero motion), weights
w_n and payload f_n: A(v) = sum_n w_n [f_n, 1] K(v - p_n), K = separable Gaussian (sigma = 1 HR px, 7 taps) * bilinear, computed as a
bilinear scatter (scatter_add) followed by the blur. Outputs: the normalised map X = A[:C] / (A[C] + eps) and the log-coverage
log(A[C] + eps). The grid is padded by the blur radius so points just outside the image still give their Gaussian tails. Positions in
half precision are refused (BF16 rounds HR coordinates to whole pixels).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

SIGMA = 1.0
RADIUS = 3  # 7 taps


def gaussian_taps(sigma: float = SIGMA, radius: int = RADIUS, dtype=torch.float32, device=None) -> torch.Tensor:
    x = torch.arange(-radius, radius + 1, dtype=torch.float64)
    taps = torch.exp(-0.5 * (x / sigma) ** 2)
    return (taps / taps.sum()).to(dtype=dtype, device=device)


def bilinear_scatter(values: torch.Tensor, pos: torch.Tensor, hw: tuple[int, int], pad: int = 0) -> torch.Tensor:
    """`values [B, N, C]` scattered at `pos [B, N, 2]` (x, y) onto `[B, C, H + 2·pad, W + 2·pad]`; corners outside are dropped."""
    batch, _, channels = values.shape
    height, width = hw[0] + 2 * pad, hw[1] + 2 * pad
    x, y = pos[..., 0] + pad, pos[..., 1] + pad
    x0, y0 = torch.floor(x), torch.floor(y)
    fx, fy = x - x0, y - y0
    x0, y0 = x0.long(), y0.long()
    out = values.new_zeros(batch, height * width, channels)
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            xi, yi = x0 + dx, y0 + dy
            valid = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
            index = (yi.clamp(0, height - 1) * width + xi.clamp(0, width - 1)).unsqueeze(-1).expand(-1, -1, channels)
            contrib = values * (wx * wy * valid).unsqueeze(-1)
            if torch.is_grad_enabled():
                out = out.scatter_add(1, index, contrib)
            else:
                out.scatter_add_(1, index, contrib)
            del index, contrib
    return out.transpose(1, 2).reshape(batch, channels, height, width)


def blur(grid: torch.Tensor, sigma: float = SIGMA, radius: int = RADIUS) -> torch.Tensor:
    """Separable Gaussian blur with zero padding, per channel. The result must be exactly zero where the 7 x 7 window holds only zeros
    (the normalisation turns any residue into noise): on the CPU a direct sum of shifted slices, on a GPU a depthwise convolution."""
    taps = gaussian_taps(sigma, radius, grid.dtype, grid.device)
    if grid.device.type == "cpu":
        h, w = grid.shape[-2:]
        x = F.pad(grid, (radius, radius))
        out = sum(taps[i] * x[..., i:i + w] for i in range(2 * radius + 1))
        y = F.pad(out, (0, 0, radius, radius))
        return sum(taps[i] * y[..., i:i + h, :] for i in range(2 * radius + 1))
    channels = grid.shape[1]
    out = F.conv2d(grid, taps.view(1, 1, 1, -1).expand(channels, 1, 1, -1), padding=(0, radius), groups=channels)
    return F.conv2d(out, taps.view(1, 1, -1, 1).expand(channels, 1, -1, 1), padding=(radius, 0), groups=channels)


def splat(payload: torch.Tensor, pos: torch.Tensor, weight: torch.Tensor, hw: tuple[int, int], eps: float = 1e-6
          ) -> tuple[torch.Tensor, torch.Tensor]:
    """`payload [B, N, C]`, `pos [B, N, 2]`, `weight [B, N]` -> (`X [B, C, H, W]`, `log_coverage [B, 1, H, W]`)."""
    if pos.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"splat positions must be float32/float64, got {pos.dtype}")
    if payload.ndim != 3 or pos.shape != (*payload.shape[:2], 2) or weight.shape != payload.shape[:2]:
        raise ValueError(f"expected payload [B, N, C], pos [B, N, 2], weight [B, N]; got {tuple(payload.shape)}, {tuple(pos.shape)}, "
                         f"{tuple(weight.shape)}")
    dtype = pos.dtype
    with torch.autocast(pos.device.type, enabled=False):
        values = torch.cat([payload.to(dtype), torch.ones_like(weight, dtype=dtype).unsqueeze(-1)], dim=-1)
        values = values * weight.to(dtype).unsqueeze(-1)
        grid = blur(bilinear_scatter(values, pos, hw, pad=RADIUS))
        acc = grid[..., RADIUS:RADIUS + hw[0], RADIUS:RADIUS + hw[1]]
        coverage = acc[:, -1:] + eps
        return acc[:, :-1] / coverage, torch.log(coverage)


def lr_to_hr(coords: torch.Tensor, scale: int = 4) -> torch.Tensor:
    """LR pixel coordinates -> HR pixel coordinates (MATLAB bicubic centre alignment)."""
    return scale * coords + (scale - 1) / 2
