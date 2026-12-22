# SPDX-License-Identifier: Apache-2.0
# Adapted from latrixlabs/obs-splat (Apache-2.0); see SOURCE.md.
"""Running ObsSplat over a clip: strict FP32, spatial tiles, a region of interest and scene cuts.

From `obssplat/utils/precision.py` (IEEE FP32, scoped here), `obssplat/runtime/tiled.py` (tiles, ROI, the tile size from the free VRAM
with the release's figure for its pure-PyTorch backend) and `obssplat/runtime/streaming.py` (scene cuts and the frames held across
them).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from graft_restore.obssplat.network import CORE_SCALE, ObsSplat

TILE, OVERLAP, HALO = 448, 32, 16
TILE_CANDIDATES = (448, 384, 320, 256, 192, 128)
ENCODE_BYTES_PER_FRAME_PIXEL = 5000  # the release's measured peak of its pure-PyTorch CUDA backend over a 20-frame window
CUT_MIN, CUT_K, CUT_LOOKAHEAD, CUT_PROBE_H = 18.0, 6.0, 6, 64
HOST_GROUP_BYTES = 2 << 30  # the stitch buffer in host memory, at most (the release's figure)

_BACKENDS = ("global", "cuda.matmul", "cudnn.conv", "cudnn.rnn")


def _backend(name: str):
    obj = torch.backends
    for part in ("" if name == "global" else name).split("."):
        obj = getattr(obj, part) if part else obj
    return obj


@contextlib.contextmanager
def strict_fp32():
    """IEEE FP32 for float32 matmuls and cuDNN convolutions inside the block, the previous settings back after it (other models of
    the worker keep their TF32 choice). The release switches TF32 off for the whole process instead."""
    if hasattr(torch.backends, "fp32_precision") and hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        saved = {name: _backend(name).fp32_precision for name in _BACKENDS if hasattr(_backend(name), "fp32_precision")}
        try:
            for name in saved:
                _backend(name).fp32_precision = "ieee"
            yield
        finally:
            for name, value in saved.items():
                _backend(name).fp32_precision = value
        return
    saved_legacy = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved_legacy


def auto_tile(h: int, w: int, scale: int, free_bytes: int | None, *, halo: int = HALO, window: int = 20) -> int:
    """The largest LR tile (448 down to 128) whose window encode fits in 72 % of the free VRAM (None: no GPU, 448)."""
    if free_bytes is None:
        return TILE
    usable = max(512 << 20, int(free_bytes * 0.72))
    render_per_px = max(CORE_SCALE**2, scale**2) * 64
    for candidate in TILE_CANDIDATES:
        px = min(h, candidate + 2 * halo) * min(w, candidate + 2 * halo)
        if (512 << 20) + window * px * ENCODE_BYTES_PER_FRAME_PIXEL + px * render_per_px <= usable:
            return candidate
    return TILE_CANDIDATES[-1]


def starts(length: int, tile: int, overlap: int) -> list[int]:
    if not 0 <= overlap < tile:
        raise ValueError(f"need 0 <= overlap < tile, got {overlap}, {tile}")
    if length <= tile:
        return [0]
    out = list(range(0, length - tile + 1, tile - overlap))
    if out[-1] != length - tile:
        out.append(length - tile)
    return out


def tile_boxes(h: int, w: int, tile: int, overlap: int) -> list[tuple[int, int, int, int]]:
    return [(y, x, min(y + tile, h), min(x + tile, w)) for y in starts(h, tile, overlap) for x in starts(w, tile, overlap)]


def blend_weights(box, h: int, w: int, scale: int, overlap: int, device=None) -> torch.Tensor:
    """Linear ramps over the overlap with neighbouring boxes (none at the frame border)."""
    axes = []
    for lo, hi, length in ((box[0], box[2], h), (box[1], box[3], w)):
        axis = torch.ones((hi - lo) * scale, device=device)
        n = min(overlap * scale, len(axis) // 2)
        if n:
            ramp = torch.arange(1, n + 1, device=device, dtype=torch.float32) / (n + 1)
            if lo > 0:
                axis[:n] = ramp
            if hi < length:
                axis[-n:] = ramp.flip(0)
        axes.append(axis)
    return axes[0][:, None] * axes[1][None, :]


def tiled_video(model: ObsSplat, frames: torch.Tensor, scale: int, time_scale: int, exposure: torch.Tensor | None, *, tile: int,
                overlap: int = OVERLAP, halo: int = HALO, budget: int | None = None, on_window: Callable[[], None] | None = None,
                stitch_device: torch.device | None = None, group: int = 64) -> Iterator[torch.Tensor]:
    """`model.video` with overlapping LR tiles: each tile is encoded with `halo` LR pixels of context, its own box cut out of the output and
    blended with linear ramps over `overlap`. Frames that fit one tile take `model.video` unchanged. Chunks `[n, 3, s·h, s·w]`; a window's
    output frames are stitched `group` at a time on `stitch_device` (the tiles encoded again per group when a window has more)."""
    num_in, _, h, w = frames.shape
    s = scale
    if max(h, w) <= tile:
        yield from model.video(frames, scale, time_scale, exposure, budget=budget, on_window=on_window)
        return
    overlap = min(overlap, max(8, tile // 4 // 8 * 8)) if overlap > 0 else 0
    stitch = stitch_device or frames.device
    boxes = tile_boxes(h, w, tile, overlap)
    weights = [blend_weights(b, h, w, s, overlap, stitch) for b in boxes]
    norm = torch.zeros(h * s, w * s, device=stitch)
    for (y0, x0, y1, x1), wt in zip(boxes, weights, strict=True):
        norm[y0 * s:y1 * s, x0 * s:x1 * s] += wt
    contexts: dict[tuple[int, int, int, int], list] = {}
    for (y0, x0, y1, x1), wt in zip(boxes, weights, strict=True):
        ctx = (max(0, y0 - halo), max(0, x0 - halo), min(h, y1 + halo), min(w, x1 + halo))
        contexts.setdefault(ctx, []).append(((y0, x0, y1, x1), wt))
    total = (num_in - 1) * time_scale + 1
    with torch.no_grad(), model.autocast(frames.device):
        for w0, w1, own0, own1 in model.windows(num_in):
            n = torch.arange(own0 * time_scale, min(own1 * time_scale, total), device=frames.device)
            all_interval, all_tau = n // time_scale - w0, (n % time_scale).float() / time_scale
            for g0 in range(0, len(all_tau), group):
                interval, tau = all_interval[g0:g0 + group], all_tau[g0:g0 + group]
                out = torch.zeros(len(tau), 3, h * s, w * s, device=stitch)
                for (cy0, cx0, cy1, cx1), members in contexts.items():
                    if on_window is not None:
                        on_window()
                    patch = frames[w0:w1, :, cy0:cy1, cx0:cx1].unsqueeze(0)
                    state = model.encode(patch, exposure=None if exposure is None else exposure[w0:w1].unsqueeze(0))
                    chunk = model.render_batch(cy1 - cy0, cx1 - cx0, s, len(tau), budget)
                    for c0 in range(0, len(tau), chunk):
                        o = model.render(state, interval[c0:c0 + chunk], tau[c0:c0 + chunk], scale=s)
                        for (y0, x0, y1, x1), wt in members:
                            oy, ox = (y0 - cy0) * s, (x0 - cx0) * s
                            crop = o[:, :, oy:oy + (y1 - y0) * s, ox:ox + (x1 - x0) * s].float().to(stitch)
                            out[c0:c0 + chunk, :, y0 * s:y1 * s, x0 * s:x1 * s] += crop * wt
                        del o
                    del state
                yield out.div_(norm)  # in place: the stitch buffer is the only full-size copy on its device


@dataclass(frozen=True)
class MemoryPlan:
    tile: int  # LR tile size
    budget: int | None  # render batch budget in bytes (None: no GPU)
    stitch_on_card: bool  # the output frames of a group are stitched on the card
    group: int  # output frames stitched together
    stitch_bytes: int  # card memory the stitch buffer takes (0 when it is on the host)


def memory_plan(h: int, w: int, scale: int, free: int | None, total: int | None, *, tile: int = 0,
                group_bytes: int = 2 << 30) -> MemoryPlan:
    """Tile size, render budget and where to stitch, from the free card memory (None: the CPU). As the release does, a group of output
    frames (float32) is stitched on the card in up to an eighth of the free memory (at most `group_bytes`), else on the host in up to
    2 GiB; a window with more output frames than a group encodes its tiles again per group. The card's stitch buffer is taken out of
    the free memory before the tile and the render budget are sized from what is left."""
    frame_bytes = 3 * h * scale * w * scale * 4
    host_group = max(1, min(group_bytes, HOST_GROUP_BYTES) // frame_bytes)
    if free is None:
        return MemoryPlan(tile or TILE, None, False, host_group, 0)
    card_bytes = min(group_bytes, free // 8)
    on_card = frame_bytes * 2 <= card_bytes
    group = card_bytes // frame_bytes if on_card else host_group
    stitch_bytes = group * frame_bytes if on_card else 0
    left = max(512 << 20, free - stitch_bytes)
    size = tile if tile > 0 else auto_tile(h, w, scale, left)
    return MemoryPlan(size, min(total // 4, left // 2), on_card, group, stitch_bytes)


def roi_video(model: ObsSplat, frames: torch.Tensor, box: tuple[int, int, int, int], scale: int, time_scale: int,
              exposure: torch.Tensor | None, *, tile: int, halo: int = HALO, **kwargs) -> Iterator[torch.Tensor]:
    """The LR box (y0, x0, y1, x1) at `scale` with `halo` LR pixels of context; boxes larger than `tile` are tiled."""
    h, w = frames.shape[-2:]
    y0, x0, y1, x1 = box
    if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
        raise ValueError(f"ROI {box} is outside the {w}x{h} frame")
    cy0, cx0, cy1, cx1 = max(0, y0 - halo), max(0, x0 - halo), min(h, y1 + halo), min(w, x1 + halo)
    oy, ox = (y0 - cy0) * scale, (x0 - cx0) * scale
    for out in tiled_video(model, frames[:, :, cy0:cy1, cx0:cx1], scale, time_scale, exposure, tile=tile, halo=halo, **kwargs):
        yield out[:, :, oy:oy + (y1 - y0) * scale, ox:ox + (x1 - x0) * scale]


def luma_diffs(frames: torch.Tensor) -> list[float]:
    """Per frame, the mean absolute difference (0..255) of its 64-px-high BT.601 luma thumbnail from the previous one (0 for the first)."""
    _, _, h, w = frames.shape
    size = (CUT_PROBE_H, max(8, round(w * CUT_PROBE_H / max(1, h))))
    diffs, prev = [], None
    for f in frames:
        rgb = F.interpolate(f[None].float() * 255.0, size=size, mode="area")[0]
        thumb = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
        diffs.append(0.0 if prev is None else float((thumb - prev).abs().mean()))
        prev = thumb
    return diffs


def shots(diffs: list[float], cut_min: float = CUT_MIN, cut_k: float = CUT_K, lookahead: int = CUT_LOOKAHEAD) -> list[tuple[int, int]]:
    """Shots [a, b) of a clip: a hard cut before frame j when its difference exceeds max(cut_min, cut_k · median) of the differences
    around it (up to `lookahead` of the shot's earlier frames and the next `lookahead` frames), as the release splits a stream."""
    import statistics

    out, start, past = [], 0, []
    for j in range(len(diffs)):
        if j > start:
            near = past[-lookahead:] + diffs[j + 1:j + 1 + lookahead]
            med = statistics.median(near) if near else 0.0
            if diffs[j] > max(cut_min, cut_k * med):
                out.append((start, j))
                start, past = j, []
                continue
            past.append(diffs[j])
    out.append((start, len(diffs)))
    return out


def hold_counts(time_scale: int) -> tuple[int, int]:
    """Output frames across a cut: (copies of the shot's last frame, copies of the next shot's first frame); together time_scale - 1."""
    before = (time_scale - 1) // 2
    return before, time_scale - 1 - before
