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


def mosaic(tile: Callable[[int, int], torch.Tensor], rows: int, cols: int, *, keep: tuple[int, int], overlap: tuple[int, int]) -> torch.Tensor:
    """`[B, C, F, H, W]` of `rows` x `cols` tiles, on the CPU: `tile(i, j)` makes one, which leaves the accelerator before the next is made,
    and the `overlap` (height, width) with the tiles above and left of it is blended. Each but the last gives its first `keep` pixels."""
    above: list[torch.Tensor] = []
    result = []
    for i in range(rows):
        row, kept = [], []
        for j in range(cols):
            t = tile(i, j).cpu()
            if i > 0:
                t = blend(above[j], t, overlap[0], 3)
            if j > 0:
                t = blend(row[j - 1], t, overlap[1], 4)
            row.append(t)
            kept.append(t[:, :, :, : keep[0] if i < rows - 1 else None, : keep[1] if j < cols - 1 else None])
        result.append(torch.cat(kept, dim=4))
        above = row
    return torch.cat(result, dim=3)


def _grid(fn: Callable, x: torch.Tensor, *, tile: int, stride: int, ratio: int, encode: bool, check: Callable | None) -> torch.Tensor:
    """Run `fn` over overlapping spatial tiles of `x` (pixels when encoding, latents when decoding) and blend the seams
    (on the CPU, where decoded pixels stay; latents go back to the device of `x`)."""
    h, w = x.shape[3], x.shape[4]
    if encode:
        in_tile, in_stride, out_tile, out_stride = tile, stride, tile // ratio, stride // ratio
        out_h, out_w = h // ratio, w // ratio
    else:
        in_tile, in_stride, out_tile, out_stride = tile // ratio, stride // ratio, tile, stride
        out_h, out_w = h * ratio, w * ratio

    def tile_at(i: int, j: int) -> torch.Tensor:
        out = fn(x[:, :, :, i * in_stride: i * in_stride + in_tile, j * in_stride: j * in_stride + in_tile])
        if check is not None:
            check()
        return out

    out = mosaic(tile_at, len(range(0, h, in_stride)), len(range(0, w, in_stride)), keep=(out_stride, out_stride),
                 overlap=(out_tile - out_stride, out_tile - out_stride))[:, :, :, :out_h, :out_w]
    return out.to(x.device) if encode else out  # latents are small, and what follows expects them where the pixels were


def spatial(fn: Callable, x: torch.Tensor, *, tile: int, overlap: int, encode: bool, check: Callable | None = None) -> torch.Tensor:
    """Tile `x` spatially when it is larger than `tile` pixels (sample units); `overlap` pixels are blended."""
    tile = max(tile // SPATIAL, 1) * SPATIAL
    overlap = min(max(overlap // SPATIAL, 1) * SPATIAL, tile - SPATIAL) if tile > SPATIAL else 0
    h, w = (x.shape[3], x.shape[4]) if encode else (x.shape[3] * SPATIAL, x.shape[4] * SPATIAL)
    if (h <= tile and w <= tile) or overlap <= 0:
        return fn(x)
    return _grid(fn, x, tile=tile, stride=tile - overlap, ratio=SPATIAL, encode=encode, check=check)
