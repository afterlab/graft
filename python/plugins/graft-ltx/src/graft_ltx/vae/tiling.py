"""Spatial tiling for the LTX-2.5 video VAE (linear-blended overlaps). Sizes are in pixels; the VAE's spatial ratio is 32."""

from __future__ import annotations

from collections.abc import Callable

import torch

SPATIAL = 32


def blend(a: torch.Tensor, b: torch.Tensor, extent: int, dim: int) -> torch.Tensor:
    """Linearly blend the trailing `extent` of `a` into the leading `extent` of `b` along `dim` (in place on b)."""
    extent = min(a.shape[dim], b.shape[dim], extent)
    if extent <= 0:
        return b
    ramp = torch.arange(extent, device=b.device, dtype=b.dtype) / extent
    shape = [1] * b.ndim
    shape[dim] = extent
    ramp = ramp.view(shape)
    head = b.narrow(dim, 0, extent)
    tail = a.narrow(dim, a.shape[dim] - extent, extent)
    head.copy_(tail * (1 - ramp) + head * ramp)
    return b


def tile_intervals(length: int, tile: int, stride: int, minimum: int) -> list[tuple[int, int]]:
    """Overlapping `[start, end)` tiles covering `[0, length)`; a trailing remnant shorter than `minimum` is merged into the previous tile."""
    if length <= tile:
        return [(0, length)]
    starts = list(range(0, length, stride))
    while len(starts) > 1 and length - starts[-1] < minimum:
        starts.pop()
    return [(s, min(s + tile, length)) for s in starts[:-1]] + [(starts[-1], length)]


def _grid(fn: Callable, x: torch.Tensor, *, tile: int, stride: int, ratio: int, encode: bool, check: Callable | None) -> torch.Tensor:
    """Run `fn` over overlapping spatial tiles of `x` (pixels when encoding, latents when decoding) and blend the seams."""
    h, w = x.shape[3], x.shape[4]
    if encode:
        in_tile, in_stride, out_tile, out_stride = tile, stride, tile // ratio, stride // ratio
        out_h, out_w = h // ratio, w // ratio
    else:
        in_tile, in_stride, out_tile, out_stride = tile // ratio, stride // ratio, tile, stride
        out_h, out_w = h * ratio, w * ratio
    blend_extent = out_tile - out_stride
    rows = []
    for i in range(0, h, in_stride):
        row = []
        for j in range(0, w, in_stride):
            row.append(fn(x[:, :, :, i: i + in_tile, j: j + in_tile]))
            if check is not None:
                check()
        rows.append(row)
    result = []
    for i, row in enumerate(rows):
        cols = []
        for j, t in enumerate(row):
            if i > 0:
                t = blend(rows[i - 1][j], t, blend_extent, 3)
            if j > 0:
                t = blend(row[j - 1], t, blend_extent, 4)
            cols.append(t[:, :, :, :out_stride, :out_stride])
        result.append(torch.cat(cols, dim=4))
    return torch.cat(result, dim=3)[:, :, :, :out_h, :out_w]


def spatial(fn: Callable, x: torch.Tensor, *, tile: int, overlap: int, encode: bool, check: Callable | None = None) -> torch.Tensor:
    """Tile `x` spatially when it is larger than `tile` pixels (sample units); `overlap` pixels are blended."""
    tile = max(tile // SPATIAL, 1) * SPATIAL
    overlap = min(max(overlap // SPATIAL, 1) * SPATIAL, tile - SPATIAL) if tile > SPATIAL else 0
    h, w = (x.shape[3], x.shape[4]) if encode else (x.shape[3] * SPATIAL, x.shape[4] * SPATIAL)
    if (h <= tile and w <= tile) or overlap <= 0:
        return fn(x)
    return _grid(fn, x, tile=tile, stride=tile - overlap, ratio=SPATIAL, encode=encode, check=check)
