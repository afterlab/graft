"""Check of the bislerp latent resize, on the CPU: every output value against the formula worked out one pixel at a time in
double precision, at scales up and down; the length of every vector against the bilinear resize of the lengths; a constant
latent and a resize to the same size stay as they are; a video latent is resized frame by frame."""

from __future__ import annotations

import math

import torch
from graft_core.latent.bislerp import bislerp

TOL = 1e-4


def _arc(a: list[float], b: list[float], t: float) -> list[float]:
    """The point at `t` on the arc between two directions, with the length interpolated linearly."""
    la, lb = math.hypot(*a), math.hypot(*b)
    ua, ub = [v / la for v in a], [v / lb for v in b]
    w = math.acos(max(-1.0, min(1.0, sum(p * q for p, q in zip(ua, ub)))))
    ka, kb = (1 - t, t) if math.sin(w) < 1e-4 else (math.sin((1 - t) * w) / math.sin(w), math.sin(t * w) / math.sin(w))
    length = (1 - t) * la + t * lb
    return [(ka * p + kb * q) * length for p, q in zip(ua, ub)]


def _tap(i: int, n_in: int, n_out: int) -> tuple[int, int, float]:
    pos = min(max((i + 0.5) * n_in / n_out - 0.5, 0.0), n_in - 1.0)
    lo = int(pos)
    return lo, min(lo + 1, n_in - 1), pos - lo


def expected(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """`[C, H, W]` resized pixel by pixel: along the width, then along the height."""
    _, h, w = x.shape
    px = x.double().permute(1, 2, 0).tolist()
    rows = []
    for i in range(size[0]):
        y0, y1, ty = _tap(i, h, size[0])
        row = []
        for j in range(size[1]):
            x0, x1, tx = _tap(j, w, size[1])
            row.append(_arc(_arc(px[y0][x0], px[y0][x1], tx), _arc(px[y1][x0], px[y1][x1], tx), ty))
        rows.append(row)
    return torch.tensor(rows).permute(2, 0, 1).float()


def run(family=None, ctx=None) -> list[str]:
    problems = []
    x = torch.randn((1, 4, 8, 10), generator=torch.Generator().manual_seed(0))
    for size in ((12, 15), (16, 20), (8, 10), (5, 7)):
        out = bislerp(x, size)
        off = (out[0] - expected(x[0], size)).abs().max().item()
        if off > TOL:
            problems.append(f"bislerp 8x10 -> {size[0]}x{size[1]}: off the formula by {off:.2e}")
        lengths = torch.nn.functional.interpolate(x.norm(dim=1, keepdim=True), size=size, mode="bilinear", align_corners=False)
        off = (out.norm(dim=1, keepdim=True) - lengths).abs().max().item()
        if off > TOL:
            problems.append(f"bislerp 8x10 -> {size[0]}x{size[1]}: vector lengths off the bilinear ones by {off:.2e}")
    if not torch.allclose(bislerp(x, (8, 10)), x, atol=TOL):
        problems.append("bislerp: a resize to the same size changed the latent")
    flat = torch.tensor([1.0, -2.0, 3.0, 0.5]).view(1, 4, 1, 1)
    if not torch.allclose(bislerp(flat.expand(1, 4, 8, 8), (12, 12)), flat.expand(1, 4, 12, 12), atol=TOL):
        problems.append("bislerp: a constant latent did not stay constant")
    clip = torch.stack([x[0], -2 * x[0].flip(-1)], dim=1)[None]
    frames = torch.stack([bislerp(clip[:, :, i], (12, 15)) for i in range(2)], dim=2)
    if not torch.equal(bislerp(clip, (12, 15)), frames):
        problems.append("bislerp: a video latent is not resized frame by frame")
    return problems
