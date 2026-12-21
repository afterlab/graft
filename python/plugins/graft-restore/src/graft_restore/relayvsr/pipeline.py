"""RelayVSR collaborative streaming, after kopperx/RelayVSR `refvsr_inference/runtime/streaming.py` (Apache-2.0).

Reference frames are made at every `window - 1`-th frame (0, 15, 30, ... with the default 16) and at the last frame:
the reference model denoises one latent frame from noise in one step, conditioned on the frame and on the reference
frames before it (its KV cache spans the whole video). The decoder then runs over each window of `window` frames, from
one reference to the next, with fresh frame history per window; the first frame of a later window repeats the previous
window's last frame, so it only refreshes the history and is not emitted twice.

Beyond the release: a new window brings a new pair of references, so fine texture changes from one frame to the next there
(a pulse every `window - 1` frames on still footage, strongest with the x2 files). `blend` frames after each window end are
therefore also decoded with the references and the history of the window before and faded into the new ones; 0 is the release.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator

import torch
import torch.nn.functional as F

from graft_core.toolkit.video import tile_weight, tiles
from graft_restore.relayvsr import local
from graft_restore.relayvsr.flash import RelayFlash
from graft_restore.relayvsr.wan import RelayWan

OVERLAP = 8  # tokens two parts share: 64 input px at x4, 128 at x2
MIN_PART = 24  # tokens: a part whose longer side is no longer than this is not cut again


def padded(frame: torch.Tensor, stride: int) -> torch.Tensor:
    """`[H, W, 3]` 0..1 -> `[1, 3, H', W']` in -1..1, replicate-padded at the bottom and right to multiples of `stride`."""
    x = frame.permute(2, 0, 1)[None].float() * 2 - 1
    h, w = x.shape[-2:]
    return F.pad(x, (0, (-w) % stride, 0, (-h) % stride), mode="replicate")


def keyframes(total: int, window: int) -> list[tuple[int, int]]:
    """The windows (start, end) of a `total`-frame video: consecutive windows share their end frame."""
    if total < 1:
        return []
    spans, start = [], 0
    while True:
        end = min(start + window - 1, total - 1)
        spans.append((start, end))
        if end >= total - 1:
            return spans
        start = end


def part_sizes(h: int, w: int, stride: int) -> Iterator[tuple[int, int]]:
    """Ever smaller parts (rows, columns, in tokens) for an `h` x `w` frame: each time the longer side of a part is cut into one more."""
    grid = [math.ceil(h / stride), math.ceil(w / stride)]
    counts = [1, 1]
    size = list(grid)
    while max(size) > MIN_PART:
        k = 0 if size[0] > size[1] else 1
        counts[k] += 1
        size[k] = math.ceil((grid[k] + (counts[k] - 1) * OVERLAP) / counts[k])
        yield size[0], size[1]


def parts(h: int, w: int, stride: int, part: tuple[int, int]) -> list:
    """The overlapping tiles of `part` tokens over an `h` x `w` frame, in tokens of `stride` px."""
    return tiles(math.ceil(h / stride), math.ceil(w / stride), *part, OVERLAP)


def upscale(wan: RelayWan, flash: RelayFlash, frames: torch.Tensor, *, window: int, noise: Callable[[int, tuple[int, ...]], torch.Tensor],
            prompt: torch.Tensor, device: torch.device, on_frame: Callable[[int], None] | None = None, blend: int = 0,
            part: tuple[int, int] | None = None) -> torch.Tensor:
    """`frames` `[F, H, W, 3]` 0..1 -> `[F, sH, sW, 3]` 0..1 (float32, on the CPU); `noise(k, shape)` gives reference k's noise for the whole
    frame; `blend` frames after a window end fade from the window before into the new one. `part` (rows, columns in tokens, from `part_sizes`)
    runs the frame in parts of that size, one after the other; `on_frame` then counts the frames of all parts."""
    if wan.cfg.scale != flash.cfg.scale:
        raise ValueError(f"the reference model is x{wan.cfg.scale} and the decoder x{flash.cfg.scale}")
    scale, stride = wan.cfg.scale, wan.cfg.stride
    total, h, w = frames.shape[:3]
    out = torch.empty(total, h * scale, w * scale, 3)
    run = lambda box: _stream(wan, flash, frames, window, noise, prompt, device, blend, box)  # noqa: E731
    try:
        if part is None:
            for i, y in run(None):
                out[i] = _picture(y[..., :h * scale, :w * scale]).cpu()
                if on_frame is not None:
                    on_frame(i)
            return out
        out.zero_()
        weights = torch.zeros(h * scale, w * scale, 1)
        for n, t in enumerate(parts(h, w, stride, part)):
            s = stride * scale
            y0, x0, y1, x1 = t.y0 * s, t.x0 * s, min(t.y1 * s, h * scale), min(t.x1 * s, w * scale)  # without the padding
            weight = tile_weight(t, s)[:y1 - y0, :x1 - x0, None]
            weights[y0:y1, x0:x1] += weight
            weight = weight.to(device)
            for i, y in run((t.y0, t.y1, t.x0, t.x1)):
                out[i, y0:y1, x0:x1] += (_picture(y[..., :y1 - y0, :x1 - x0]) * weight).cpu()
                if on_frame is not None:
                    on_frame(n * total + i)
        return out.div_(weights)
    finally:
        local.clear_plans()


def _picture(y: torch.Tensor) -> torch.Tensor:
    """`[1, 3, H, W]` in -1..1 -> `[H, W, 3]` 0..1 in float32."""
    return ((y[0].float() + 1) / 2).clamp(0, 1).permute(1, 2, 0)


def _stream(wan, flash, frames, window, noise, prompt, device, blend, box) -> Iterator[tuple[int, torch.Tensor]]:
    """One pass over the clip: frame index and the decoded, still padded frame, in order. `box` (y0, y1, x0, x1 in tokens) is the part of
    the frame to run, None the whole."""
    scale, stride = wan.cfg.scale, wan.cfg.stride
    stream = wan.begin(prompt)
    count = 0

    def lr(i: int) -> torch.Tensor:
        x = padded(frames[i], stride)
        if box is not None:
            x = x[..., box[0] * stride:box[1] * stride, box[2] * stride:box[3] * stride]
        return x.to(device)

    def reference(i: int) -> list:
        nonlocal count
        lat = stride * scale // 16  # latent px per token
        h, w = (math.ceil(n / stride) * lat for n in frames.shape[1:3])
        z = noise(count, (1, wan.cfg.in_channels, 1, h, w)).to(device=device, dtype=torch.float32)
        if box is not None:
            z = z[..., box[0] * lat:box[1] * lat, box[2] * lat:box[3] * lat]
        count += 1
        latent = z - wan.step(stream, z, lr(i)).float()  # one Euler step from sigma 1 to 0
        return flash.prime(latent[:, :, 0])

    spans = keyframes(frames.shape[0], max(2, int(window)))
    start_ref = reference(0)
    before = None  # the window before: its start and end references and the decoder's history
    for n, (a, b) in enumerate(spans):
        end_ref = start_ref if b == a else reference(b)
        history = None
        for i in range(a, b + 1):
            x = lr(i)
            y, history = flash.decode(x, start_ref, end_ref, history)
            if n > 0 and i == a:
                continue
            if before is not None and i - a <= blend:
                old, kept = flash.decode(x, *before)
                before = (before[0], before[1], kept)
                y = torch.lerp(old.float(), y.float(), (i - a) / (blend + 1))
            else:
                before = None
            yield i, y
        before = (start_ref, end_ref, history) if blend > 0 else None
        start_ref = end_ref
