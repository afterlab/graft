"""Chunked and tiled runs of causal video VAEs.

A causal video VAE carries state from one time chunk to the next (`CausalState`, a feature cache): every chunk after
the first sees the previous chunk's last frames through it, so chunking in time is exact and needs no overlap or
blend. Spatial tiles are independent causal runs over the whole clip, blended where they overlap with linear ramps.

- `causal_chunks` / `causal_run`: the chunk iterator (the first item alone, then `step` at a time).
- `spans` / `tiles` / `tile_weight`: overlapping spatial tiles and their blend ramps.
- `plan_tiles`: chunk length and tile size from a memory estimate. The time chunk shrinks first; if even the
  shortest chunk does not fit whole, the spatial tile grows from its minimum while it fits. `TilePlan.smaller` is the
  next plan after an out-of-memory failure (callers retry after leaving the except block, so the failed attempt's
  tensors are freed with its traceback).
- `Canvas`: the output side. Chunks computed on the GPU are copied non-blocking through one pinned staging buffer into
  a preallocated CPU output (the copy of one chunk overlaps the compute of the next); tiled runs accumulate into the
  output with a one-channel weight on the output's device and divide in place at the end.
- `device_budget`: the bytes a run may use beside what is resident, by memory mode.
- `temporal_run`: overlapping temporal tiles for a video VAE that does not carry state between chunks (each tile
  runs on its own); the tiles' outputs are blended along time with linear ramps over their overlaps.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

import torch

RESERVE = 512 << 20  # bytes left free beside a run's estimate (allocator slack, cuDNN workspaces)
SHARE = {"gpu": 0.9, "auto": 0.85, "model_offload": 0.75, "sequential_offload": 0.6}


class CausalState(Protocol):
    """State a causal network carries between chunks; `start()` runs before each chunk."""

    def start(self) -> None: ...


def causal_chunks(total: int, step: int, first: int = 1) -> list[tuple[int, int]]:
    """`[(start, stop)]` over `total` items: the first `first` alone, then `step` at a time (the last may be shorter)."""
    if total <= 0:
        return []
    out = [(0, min(first, total))]
    out += [(a, min(a + step, total)) for a in range(out[0][1], total, max(step, 1))]
    return out


def causal_run(step: Callable[[int, int], torch.Tensor], state: CausalState | None, chunks: Sequence[tuple[int, int]], *,
               check: Callable[[], None] | None = None) -> Iterator[tuple[int, int, torch.Tensor]]:
    """Yield `(start, stop, step(start, stop))` chunk by chunk, starting `state` before each; `check` (cancel) runs
    before each chunk."""
    for a, b in chunks:
        if check is not None:
            check()
        if state is not None:
            state.start()
        yield a, b, step(a, b)


# --- spatial tiles ------------------------------------------------------------------------------------------------


def spans(length: int, tile: int, overlap: int) -> list[tuple[int, int]]:
    """Evenly spread `[start, stop)` spans of `tile` covering `length`, neighbours overlapping by at least `overlap`
    (at most half a tile); one span when the tile covers the length."""
    if tile >= length:
        return [(0, length)]
    overlap = max(0, min(overlap, tile // 2))
    n = math.ceil((length - overlap) / (tile - overlap))
    if n < 2:
        n = 2
    starts = [round(i * (length - tile) / (n - 1)) for i in range(n)]
    return [(s, s + tile) for s in starts]


@dataclass(frozen=True)
class Tile:
    y0: int
    y1: int
    x0: int
    x1: int
    lead_y: int  # overlap with the tile above / to the left (0 on the border)
    trail_y: int
    lead_x: int
    trail_x: int


def _edges(sp: list[tuple[int, int]], i: int) -> tuple[int, int]:
    lead = sp[i - 1][1] - sp[i][0] if i > 0 else 0
    trail = sp[i][1] - sp[i + 1][0] if i + 1 < len(sp) else 0
    return max(lead, 0), max(trail, 0)


def tiles(height: int, width: int, tile_h: int, tile_w: int, overlap: int) -> list[Tile]:
    """Row-major overlapping tiles over `height` x `width`."""
    rows, cols = spans(height, tile_h, overlap), spans(width, tile_w, overlap)
    out = []
    for i, (y0, y1) in enumerate(rows):
        ly, ty = _edges(rows, i)
        for j, (x0, x1) in enumerate(cols):
            lx, tx = _edges(cols, j)
            out.append(Tile(y0, y1, x0, x1, ly, ty, lx, tx))
    return out


def _ramp(n: int, lead: int, trail: int) -> torch.Tensor:
    w = torch.ones(n)
    if lead:
        w[:lead] = torch.arange(1, lead + 1, dtype=torch.float32) / (lead + 1)
    if trail:
        w[n - trail:] = torch.minimum(w[n - trail:], torch.arange(trail, 0, -1, dtype=torch.float32) / (trail + 1))
    return w


def tile_weight(t: Tile, scale: int = 1) -> torch.Tensor:
    """`[h, w]` blend weights of tile `t` at `scale` x its units: 1 inside, linear ramps over the overlaps."""
    wy = _ramp((t.y1 - t.y0) * scale, t.lead_y * scale, t.trail_y * scale)
    wx = _ramp((t.x1 - t.x0) * scale, t.lead_x * scale, t.trail_x * scale)
    return wy[:, None] * wx[None, :]


# --- plan ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TilePlan:
    """`step` time units per chunk after the first; spatial tiles of `tile_h` x `tile_w` with `overlap` (all in the
    latent's units; a tile the size of the latent is an untiled run)."""

    step: int
    tile_h: int
    tile_w: int
    overlap: int
    height: int
    width: int
    steps: tuple[int, ...]  # allowed chunk lengths, longest first
    min_tile: int
    estimate: int = 0  # bytes the planned chunk needs (0: no estimate)

    @property
    def tiled(self) -> bool:
        return self.tile_h < self.height or self.tile_w < self.width

    def smaller(self) -> TilePlan | None:
        """The next plan after running out of memory: a shorter chunk, else 3/4 of the tile; None at the minimum."""
        shorter = [s for s in self.steps if s < self.step]
        if shorter:
            return replace(self, step=shorter[0], estimate=0)
        side = max(self.tile_h, self.tile_w)
        if side <= self.min_tile:
            return None
        side = max(self.min_tile, side * 3 // 4)
        return replace(self, tile_h=min(side, self.height), tile_w=min(side, self.width), estimate=0)


def plan_tiles(*, height: int, width: int, cost: Callable[[int, int, int], int], budget: int | None,
               steps: Sequence[int], tile: int | None = None, overlap: int, min_tile: int, grow: int) -> TilePlan:
    """The chunk length and tile size for a `height` x `width` latent. `cost(step, tile_h, tile_w)` estimates the
    bytes of one chunk; `budget` is what may be used (None: no estimate, e.g. on the CPU: the shortest chunk); `tile`
    caps the tile side (a requested tile size). The chunk shrinks first; if the shortest chunk does not fit at the
    capped size, the tile grows from `min_tile` by `grow` while it fits."""
    steps = tuple(sorted({max(1, int(s)) for s in steps}, reverse=True))
    cap_h, cap_w = (min(height, tile), min(width, tile)) if tile else (height, width)
    min_tile = max(1, min(min_tile, max(cap_h, cap_w)))
    base = TilePlan(steps[-1], cap_h, cap_w, overlap, height, width, steps, min_tile)
    if budget is None:
        return base
    for s in steps:
        need = cost(s, cap_h, cap_w)
        if need <= budget:
            return replace(base, step=s, estimate=need)
    s, side = steps[-1], min_tile
    while side < max(cap_h, cap_w):
        nxt = min(side + grow, max(cap_h, cap_w))
        if cost(s, min(nxt, cap_h), min(nxt, cap_w)) > budget:
            break
        side = nxt
    th, tw = min(side, cap_h), min(side, cap_w)
    return replace(base, step=s, tile_h=th, tile_w=tw, estimate=cost(s, th, tw))


def device_budget(device: torch.device | str, memory_mode: str | None = None) -> int | None:
    """Bytes a VAE run may use on `device` now: free memory plus what torch holds unused, times the memory mode's
    share, minus a reserve. None off the GPU (no estimate)."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    free, _total = torch.cuda.mem_get_info(device)
    free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return max(0, int(free * SHARE.get(memory_mode or "auto", SHARE["auto"])) - RESERVE)


def room_for(need: int) -> int:
    """The free memory at which `device_budget` gives `need` bytes: what a VAE's `workspace` reports, so idle models make room."""
    return int((need + RESERVE) / SHARE["auto"]) + 1


# --- output -------------------------------------------------------------------------------------------------------


class Canvas:
    """A preallocated output `out` `[C, F, H, W]` (float32, normally on the CPU) that chunks land in.

    `put(chunk, f0, y0, x0, weight)` writes `[C, f, h, w]` at frame `f0`, row `y0`, column `x0`. A GPU chunk is
    copied non-blocking into one pinned staging buffer and lands in `out` when the next chunk arrives (or at
    `finish`), so the copy overlaps the next chunk's compute; the buffer is reused only after its copy's event has
    completed. With `blend`, chunks accumulate times a `[h, w]` weight and `add_weight` sums the weights in a
    one-channel map on `out`'s device; `finish` divides in place."""

    def __init__(self, out: torch.Tensor, *, blend: bool):
        self.out = out
        self.weight = torch.zeros(1, 1, *out.shape[-2:], device=out.device, dtype=out.dtype) if blend else None
        if blend:
            out.zero_()
        self._stage: torch.Tensor | None = None
        self._pending: tuple | None = None

    def add_weight(self, y0: int, x0: int, weight: torch.Tensor) -> None:
        h, w = weight.shape
        self.weight[0, 0, y0:y0 + h, x0:x0 + w] += weight.to(self.weight.device)

    def put(self, chunk: torch.Tensor, f0: int, y0: int = 0, x0: int = 0, weight: torch.Tensor | None = None) -> None:
        self._flush()
        if chunk.device.type != "cuda" or self.out.device.type != "cpu":
            self._land(chunk, f0, y0, x0, weight)
            return
        n = chunk.numel()
        if self._stage is None or self._stage.numel() < n or self._stage.dtype != chunk.dtype:
            self._stage = torch.empty(n, dtype=chunk.dtype, pin_memory=True)
        view = self._stage[:n].view(chunk.shape)
        view.copy_(chunk, non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        self._pending = (done, view, f0, y0, x0, weight)

    def _flush(self) -> None:
        if self._pending is None:
            return
        done, view, f0, y0, x0, weight = self._pending
        self._pending = None
        done.synchronize()
        self._land(view, f0, y0, x0, weight)

    def _land(self, chunk: torch.Tensor, f0: int, y0: int, x0: int, weight: torch.Tensor | None) -> None:
        _c, f, h, w = chunk.shape
        dst = self.out[:, f0:f0 + f, y0:y0 + h, x0:x0 + w]
        src = chunk.to(dst.device)
        if weight is None:
            dst.copy_(src)
        else:
            dst.addcmul_(src.to(dst.dtype), weight.to(dst.device, dst.dtype))

    def finish(self) -> torch.Tensor:
        """Land the last chunk, divide by the summed weights (blend) and return `out`."""
        self._flush()
        if self.weight is not None:
            self.out.div_(self.weight)
        return self.out


# --- temporal tiles (no carried state) ---------------------------------------------------------------------------


def temporal_run(fn: Callable[[int, int], torch.Tensor], total: int, *, tile: int, overlap: int,
                 span_frames: Callable[[int, int], tuple[int, int]], check: Callable[[], None] | None = None) -> torch.Tensor:
    """Run `fn(a, b)` over overlapping spans of `tile` input units (latent frames for a decode, pixel frames for an
    encode) covering `total`, overlapping by `overlap` (`spans`). `fn` returns `[B, C, f, ...]` on any device;
    `span_frames(a, b)` says which output frames `[f0, f1)` that result covers (a causal VAE restarted at `a` covers
    fewer frames than its span). Where spans overlap the outputs are blended with linear ramps along time into one
    CPU float32 output, landing span by span (so only one span's output is on the device at a time)."""
    sp = spans(int(total), max(1, int(tile)), int(overlap))
    where = [span_frames(a, b) for a, b in sp]
    end = max(f1 for _f0, f1 in where)
    out: torch.Tensor | None = None
    weight = torch.zeros(end)
    for i, ((a, b), (f0, f1)) in enumerate(zip(sp, where)):
        if check is not None:
            check()
        y = fn(a, b)
        if y.shape[2] != f1 - f0:
            raise ValueError(f"temporal tile {a}..{b} gave {y.shape[2]} frames, {f1 - f0} were expected")
        lead = max(0, where[i - 1][1] - f0) if i > 0 else 0
        trail = max(0, f1 - where[i + 1][0]) if i + 1 < len(sp) else 0
        w = _ramp(f1 - f0, min(lead, f1 - f0), min(trail, f1 - f0))
        if out is None:
            out = torch.zeros(*y.shape[:2], end, *y.shape[3:])
        out[:, :, f0:f1].add_(y.float().cpu() * w.view(1, 1, -1, *[1] * (y.ndim - 3)))
        weight[f0:f1] += w
        del y
    return out.div_(weight.clamp_min(1e-12).view(1, 1, -1, *[1] * (out.ndim - 3)))
