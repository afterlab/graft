"""Spatial and temporal tiling for the LTX-2.5 video VAE (linear-blended overlaps). Sizes are in sample units (pixels and
pixel frames); the VAE's spatial ratio is 32 and temporal ratio 8."""

from __future__ import annotations

from collections.abc import Callable

import torch

SPATIAL, TEMPORAL = 32, 8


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


def _starts(n: int, length: int, overlap: int) -> list[tuple[int, int]]:
    """Latent-frame chunks `[s, e)` of at most `length` frames overlapping by `overlap`; a short remainder joins the last chunk."""
    chunks, s = [], 0
    while True:
        e = min(s + length, n)
        if n - (e - overlap) < overlap + 2:
            e = n
        chunks.append((s, e))
        if e >= n:
            return chunks
        s = e - overlap


def _place(out: torch.Tensor | None, chunk: torch.Tensor, at: int, total: int, written: int) -> tuple[torch.Tensor, int]:
    """Write `chunk` into `out` (frames, dim 2) at frame `at`, linearly blending the part that overlaps what is already
    written (`written` frames)."""
    if out is None:
        out = chunk.new_empty((chunk.shape[0], chunk.shape[1], total, *chunk.shape[3:]))
    n = chunk.shape[2]
    over = max(min(written - at, n), 0)
    if over:
        # The chunk's own first frames are the least reliable (no past context), so the old chunk wins there.
        ramp = torch.arange(over, device=chunk.device, dtype=chunk.dtype) / max(over - 1, 1)
        ramp = ramp.view(1, 1, over, 1, 1)
        chunk = chunk.clone()
        chunk[:, :, :over] = out[:, :, at: at + over] * (1 - ramp) + chunk[:, :, :over] * ramp
    out[:, :, at: at + n] = chunk
    return out, max(written, at + n)


def temporal_decode(fn: Callable, z: torch.Tensor, *, tile: int, overlap: int, check: Callable | None = None) -> torch.Tensor:
    """Decode latent frames in overlapping chunks (`tile`, `overlap` in pixel frames) and blend them. A chunk starting at
    latent `s` decodes to global pixel frames `s * 8 + p`."""
    n = z.shape[2]
    length = max(tile // TEMPORAL, 3)
    ov = min(max(overlap // TEMPORAL, 1), length - 2)
    if n <= length:
        return fn(z)
    total = (n - 1) * TEMPORAL + 1
    out, written = None, 0
    for s, e in _starts(n, length, ov):
        out, written = _place(out, fn(z[:, :, s:e]), s * TEMPORAL, total, written)
        if check is not None:
            check()
    return out


def temporal_encode(fn: Callable, x: torch.Tensor, *, tile: int, overlap: int, check: Callable | None = None) -> torch.Tensor:
    """Encode pixel frames in overlapping chunks (`tile`, `overlap` in frames) and blend the latents. The chunk of latents
    `[s, e)` is pixel frames `[s * 8, (e - 1) * 8 + 1)`."""
    n = x.shape[2]
    total = (n - 1) // TEMPORAL + 1
    length = max(tile // TEMPORAL, 3)
    ov = min(max(overlap // TEMPORAL, 1), length - 2)
    if total <= length:
        return fn(x)
    out, written = None, 0
    for s, e in _starts(total, length, ov):
        out, written = _place(out, fn(x[:, :, s * TEMPORAL: (e - 1) * TEMPORAL + 1]), s, total, written)
        if check is not None:
            check()
    return out
