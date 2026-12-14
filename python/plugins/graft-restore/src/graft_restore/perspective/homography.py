"""Homography maths and warp: pure torch, no model."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def solve_homography(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """3x3 matrix H (float64) with dst ~ H @ src for four point pairs, each [4, 2] (direct linear transform, h33 = 1)."""
    src, dst = src.double(), dst.double()
    rows, rhs = [], []
    for (x, y), (u, v) in zip(src.tolist(), dst.tolist()):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        rhs += [u, v]
    a = torch.tensor(rows, dtype=torch.float64)
    b = torch.tensor(rhs, dtype=torch.float64)
    try:
        h = torch.linalg.solve(a, b)
    except RuntimeError:
        raise ValueError("the four corners do not form a valid quadrilateral (three of them are on one line)") from None
    return torch.cat([h, torch.ones(1, dtype=torch.float64)]).reshape(3, 3)


def is_convex(quad: list[tuple[float, float]]) -> bool:
    """True when the four points, in order, make a convex non-degenerate quadrilateral."""
    signs = []
    for i in range(4):
        (x0, y0), (x1, y1), (x2, y2) = quad[i], quad[(i + 1) % 4], quad[(i + 2) % 4]
        signs.append((x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1))
    return all(s > 1e-9 for s in signs) or all(s < -1e-9 for s in signs)


def warp(frames: torch.Tensor, h_out_to_in: torch.Tensor, out_w: int, out_h: int, mode: str = "bicubic") -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `frames` [B,H,W,3] at the source position of every output pixel (pixel-centre coordinates).

    `h_out_to_in` maps output pixel coordinates to source pixel coordinates. Returns (image [B,out_h,out_w,3], valid [B,out_h,out_w]);
    valid is 1 where the source position lies inside the frame, the image there is edge-clamped.
    """
    b, h, w, _ = frames.shape
    dev = frames.device
    ys, xs = torch.meshgrid(torch.arange(out_h, dtype=torch.float64, device=dev) + 0.5, torch.arange(out_w, dtype=torch.float64, device=dev) + 0.5, indexing="ij")
    pts = torch.stack([xs, ys, torch.ones_like(xs)], dim=-1).reshape(-1, 3) @ h_out_to_in.to(dev).T
    front = pts[:, 2] > 1e-9  # points whose source position is behind the camera plane are not valid
    pts = pts[:, :2] / pts[:, 2:3].clamp(min=1e-9)
    sx, sy = pts[:, 0].reshape(out_h, out_w), pts[:, 1].reshape(out_h, out_w)
    grid = torch.stack([sx / w * 2.0 - 1.0, sy / h * 2.0 - 1.0], dim=-1).float().unsqueeze(0).expand(b, -1, -1, -1)
    img = F.grid_sample(frames.permute(0, 3, 1, 2).float(), grid, mode=mode, padding_mode="border", align_corners=False)
    if mode == "bicubic":
        img = img.clamp(0.0, 1.0)
    inside = ((sx > 0) & (sx < w) & (sy > 0) & (sy < h) & front.reshape(out_h, out_w)).float()
    return img.permute(0, 2, 3, 1).contiguous(), inside.unsqueeze(0).expand(b, -1, -1).contiguous()
