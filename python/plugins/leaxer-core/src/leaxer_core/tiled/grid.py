"""Tile geometry: the main grid and the extra passes of each seam-fix mode. Pure integer arithmetic."""

from __future__ import annotations

import math
from dataclasses import dataclass

SEAM_MODES = ["none", "band", "half_tile", "half_tile_intersections"]


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    @property
    def x1(self) -> int:
        return self.x + self.w

    @property
    def y1(self) -> int:
        return self.y + self.h

    def clipped(self, width: int, height: int) -> "Rect | None":
        x0, y0, x1, y1 = max(self.x, 0), max(self.y, 0), min(self.x1, width), min(self.y1, height)
        return Rect(x0, y0, x1 - x0, y1 - y0) if x1 > x0 and y1 > y0 else None

    def grown(self, pad: int, width: int, height: int) -> "Rect":
        """The rectangle plus `pad` pixels of context on every side, kept inside the image."""
        x0, y0 = max(self.x - pad, 0), max(self.y - pad, 0)
        return Rect(x0, y0, min(self.x1 + pad, width) - x0, min(self.y1 + pad, height) - y0)


@dataclass(frozen=True)
class Pass:
    name: str
    rects: list[Rect]
    denoise_key: str  # "denoise" (main pass) or "seam_fix_denoise"
    padding_key: str  # "tile_padding" or "seam_fix_padding"


def split(length: int, tile: int) -> list[tuple[int, int]]:
    """Cut `length` into `ceil(length / tile)` near-equal spans (none longer than `tile`), so no sliver is left at the end."""
    n = max(1, math.ceil(length / max(tile, 1)))
    edges = [round(i * length / n) for i in range(n + 1)]
    return [(edges[i], edges[i + 1] - edges[i]) for i in range(n)]


def build_passes(width: int, height: int, tile_w: int, tile_h: int, mode: str, seam_width: int) -> list[Pass]:
    """The main grid, then the passes of `mode` (see node-catalog.md 4.7)."""
    if mode not in SEAM_MODES:
        raise ValueError(f"seam_fix must be one of {SEAM_MODES}, got {mode!r}")
    cols, rows = split(width, tile_w), split(height, tile_h)
    passes = [Pass("tiles", [Rect(x, y, w, h) for y, h in rows for x, w in cols], "denoise", "tile_padding")]
    if mode == "none":
        return passes
    seams_x = [x for x, _ in cols[1:]]
    seams_y = [y for y, _ in rows[1:]]
    tw, th = max(w for _, w in cols), max(h for _, h in rows)
    if mode == "band":
        half = max(seam_width, 1) // 2
        vertical = [Rect(sx - half, y, max(seam_width, 1), h) for sx in seams_x for y, h in rows]
        horizontal = [Rect(x, sy - half, w, max(seam_width, 1)) for sy in seams_y for x, w in cols]
        names = ("band columns", "band rows")
    else:
        vertical = [Rect(sx - tw // 2, y, tw, h) for sx in seams_x for y, h in rows]
        horizontal = [Rect(x, sy - th // 2, w, th) for sy in seams_y for x, w in cols]
        names = ("half tiles over column seams", "half tiles over row seams")
    for name, rects in zip(names, (vertical, horizontal)):
        clipped = [r for r in (r.clipped(width, height) for r in rects) if r]
        if clipped:
            passes.append(Pass(name, clipped, "seam_fix_denoise", "seam_fix_padding"))
    if mode == "half_tile_intersections":
        spots = [Rect(sx - tw // 2, sy - th // 2, tw, th) for sy in seams_y for sx in seams_x]
        clipped = [r for r in (r.clipped(width, height) for r in spots) if r]
        if clipped:
            passes.append(Pass("intersections", clipped, "seam_fix_denoise", "seam_fix_padding"))
    return passes
