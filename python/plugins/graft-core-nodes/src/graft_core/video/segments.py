"""Chained segments: a clip longer than one generation is made segment by segment, each segment continuing from the
end of the one before (Wan S2V motion frames, Wan Animate 77-frame segments, H3 continuation, LTX DFR).

- `plan_segments(total, length, carry, layout)`: the segments of a `total`-frame clip. Each one generates `frames`
  pixel frames (a count the family's rule allows); every segment after the first repeats the last `carry` frames of
  the previous one as its start, so it starts at `previous.stop - carry`. The last segment is rounded up to the rule
  and its extra frames are cut (`keep`).
- `register_segment_hook(id, factory)` / `segment_hook(id)`: a family's segment generator, `hook(segment, carry)`
  -> frames `[frames, H, W, C]` on the CPU, where `carry` is the previous segment's last `carry` frames (None for
  the first). How the carry conditions the next segment (motion-frame latents, a continuation latent, a keyframe
  guide) is the family's business.
- `run_segments(plan, hook, blend=0)`: runs the hook per segment, with cancel checks and progress, and stitches the
  result: a later segment's carried frames are dropped, or cross-faded over the last `blend` of them (linear), so the
  joins match what the model generated on both sides.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from graft_core.video import frames as vf


@dataclass(frozen=True)
class Segment:
    index: int
    start: int  # first pixel frame of the clip this segment generates (its carried frames included)
    frames: int  # pixel frames it generates
    carry: int  # leading frames repeated from the previous segment (0 for the first)
    keep: int  # frames of it that end up in the clip, carried frames included

    @property
    def stop(self) -> int:
        return self.start + self.keep


def plan_segments(total: int, length: int, carry: int = 0, layout=None) -> list[Segment]:
    total, length = int(total), vf.valid_frames(layout, int(length))
    carry = max(0, int(carry))
    if total < 1:
        raise ValueError("a clip needs at least one frame")
    if carry >= length:
        raise ValueError(f"the carried frames ({carry}) must be fewer than a segment's frames ({length})")
    out = [Segment(0, 0, length, 0, min(length, total))]
    while out[-1].stop < total:
        start = out[-1].stop - carry
        need = total - start
        n = min(length, vf.valid_frames(layout, need, "up"))
        out.append(Segment(len(out), start, n, carry, min(n, need)))
    return out


class SegmentHook(Protocol):
    def __call__(self, segment: Segment, carry: torch.Tensor | None) -> torch.Tensor: ...


_HOOKS: dict[str, Callable[..., SegmentHook]] = {}


def register_segment_hook(hook_id: str, factory: Callable[..., SegmentHook]) -> None:
    _HOOKS[str(hook_id)] = factory


def segment_hook(hook_id: str, **params: Any) -> SegmentHook:
    try:
        return _HOOKS[str(hook_id)](**params)
    except KeyError:
        raise LookupError(f"no segment hook {hook_id!r} is registered (is its plugin loaded?)") from None


def run_segments(plan: list[Segment], hook: SegmentHook, *, blend: int = 0, check: Callable[[], None] | None = None,
                 progress: Callable[[int, int], None] | None = None) -> torch.Tensor:
    """The stitched clip `[total, H, W, C]` (module docstring)."""
    out: torch.Tensor | None = None
    total = plan[-1].stop
    for seg in plan:
        if check is not None:
            check()
        carry = None if out is None or seg.carry == 0 else out[seg.start:seg.start + seg.carry].clone()
        frames = hook(seg, carry).float().cpu()
        if frames.shape[0] < seg.keep:
            raise ValueError(f"segment {seg.index + 1} returned {frames.shape[0]} frames, {seg.keep} were planned")
        frames = frames[:seg.keep]
        if out is None:
            out = torch.empty(total, *frames.shape[1:])
            out[:seg.keep] = frames
        else:
            n = min(max(0, int(blend)), seg.carry)
            fresh = seg.carry - n
            if n:
                a = seg.start + fresh
                w = (torch.arange(1, n + 1, dtype=torch.float32) / (n + 1)).view(-1, *[1] * (frames.ndim - 1))
                out[a:a + n] = out[a:a + n] * (1 - w) + frames[fresh:fresh + n] * w
            out[seg.start + seg.carry:seg.stop] = frames[seg.carry:]
        if progress is not None:
            progress(seg.index + 1, len(plan))
    return out
