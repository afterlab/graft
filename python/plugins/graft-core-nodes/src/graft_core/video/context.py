"""Context windows: a video model samples a clip longer than it was trained on in overlapping temporal windows.

The `ContextWindows` node adds the sampler hook `"context_windows"` (`sampling.extensions.register_hook`) to a model's
descriptor. At every network call the hook cuts the latent `[B, C, T, h, w]` into windows of `length` latent frames
overlapping by `overlap`, calls the network once per window and fuses the predictions:

- schedules: `uniform` (evenly spread windows over the clip, the last one ending on the last frame) and `looped`
  (windows at a fixed stride that wrap around the end, so the clip loops without a seam);
- fuse weights per window frame: `pyramid` (highest in the middle), `linear` (1 inside, linear ramps over the
  overlaps with the neighbours) or `flat`; the fused prediction is the weighted sum over the weight sum, so the
  weights sum to 1 at every frame and a constant prediction comes back unchanged;
- the weighted sum and the weight sum live on the CPU (float32); the fused result moves back to the device once per
  call, so a long clip costs host memory, not VRAM, beyond one window;
- `causal_anchor`: every window that does not start at frame 0 is given the latent frame before it as an extra first
  frame whose prediction is thrown away, so a causal model's "start of the scene" bias lands on that frame;
- per window, the conditioning is cut with the latent: in every entry's extras and in the extension keyword arguments,
  5-D tensors whose third dimension is the clip's latent frame count are sliced to the window's frames, and a value
  with a `window(indices)` method (frame guides, `graft_core.video.guides.GuideMap`) is replaced by its result.
  Per-token model time `[B, N]` is sliced when the tokens divide evenly per latent frame.

Lengths are given in pixel frames and converted with the family's frames rule (`graft_core.video.frames`), so a
window is always a length the network takes. A clip no longer than one window runs exactly as without the hook.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import graft as g
import torch

from graft_core.family.registry import find_family
from graft_core.sampling import extensions
from graft_core.video import frames as vf

HOOK = "context_windows"
SCHEDULES = ("uniform", "looped")
FUSES = ("pyramid", "linear", "flat")


@dataclass(frozen=True)
class Window:
    frames: tuple[int, ...]  # latent frame indexes of the clip, in window order
    weights: torch.Tensor  # [len(frames)] fuse weights
    anchor: int | None = None  # the extra first frame (prediction discarded), or None


def _spread(total: int, length: int, overlap: int) -> list[int]:
    """Starts of evenly spread windows of `length` covering `total`, overlapping by at least `overlap`."""
    if length >= total:
        return [0]
    overlap = max(0, min(overlap, length - 1))
    n = max(2, math.ceil((total - overlap) / (length - overlap)))
    return [round(i * (total - length) / (n - 1)) for i in range(n)]


def _weights(n: int, fuse: str, lead: int, trail: int) -> torch.Tensor:
    if fuse == "flat":
        return torch.ones(n)
    if fuse == "pyramid":
        k = torch.arange(n, dtype=torch.float32)
        return torch.minimum(k + 1, n - k) / math.ceil(n / 2)
    if fuse == "linear":
        w = torch.ones(n)
        if lead:
            w[:lead] = torch.arange(1, lead + 1, dtype=torch.float32) / (lead + 1)
        if trail:
            w[n - trail:] = torch.minimum(w[n - trail:], torch.arange(trail, 0, -1, dtype=torch.float32) / (trail + 1))
        return w
    raise ValueError(f"fuse must be one of {list(FUSES)}, got {fuse!r}")


def plan(total: int, length: int, overlap: int, *, schedule: str = "uniform", fuse: str = "pyramid",
         anchor: bool = False) -> list[Window]:
    """The windows over `total` latent frames (module docstring); one window covering everything when `length`
    reaches `total`."""
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {list(SCHEDULES)}, got {schedule!r}")
    total, length = int(total), max(1, int(length))
    overlap = max(0, min(int(overlap), length - 1))
    if length >= total:
        return [Window(tuple(range(total)), torch.ones(total))]
    out: list[Window] = []
    if schedule == "uniform":
        starts = _spread(total, length, overlap)
        for i, s in enumerate(starts):
            lead = starts[i - 1] + length - s if i > 0 else 0
            trail = s + length - starts[i + 1] if i + 1 < len(starts) else 0
            out.append(Window(tuple(range(s, s + length)), _weights(length, fuse, max(lead, 0), max(trail, 0)),
                              s - 1 if anchor and s > 0 else None))
        return out
    stride = length - overlap
    count = math.ceil(total / stride)
    for i in range(count):
        s = i * stride
        frames = tuple((s + k) % total for k in range(length))
        out.append(Window(frames, _weights(length, fuse, overlap, overlap), (s - 1) % total if anchor and i > 0 else None))
    return out


def coverage(windows: list[Window], total: int) -> torch.Tensor:
    """The summed fuse weight per latent frame (every frame must be above 0)."""
    acc = torch.zeros(total)
    for w in windows:
        acc.index_add_(0, torch.tensor(w.frames), w.weights)
    return acc


def _cut(value: Any, idx: torch.Tensor, frames: list[int], total: int) -> Any:
    if isinstance(value, torch.Tensor):
        if value.ndim == 5 and value.shape[2] == total:
            return value.index_select(2, idx.to(value.device))
        return value
    window = getattr(value, "window", None)
    if callable(window) and not isinstance(value, type):
        return window(frames)
    if isinstance(value, dict):
        return {k: _cut(v, idx, frames, total) for k, v in value.items()}
    return value


def _rows(rows: list[Any], idx: torch.Tensor, frames: list[int], total: int) -> list[Any]:
    out = []
    for e in rows:
        extras = e.extras or {}
        cut = {k: _cut(v, idx, frames, total) for k, v in extras.items()}
        changed = any(cut[k] is not extras[k] for k in extras)
        out.append(g.CondEntry(cross_attn=e.cross_attn, pooled=e.pooled, extras=cut) if changed else e)
    return out


def _time(t: torch.Tensor, idx: torch.Tensor, total: int) -> torch.Tensor:
    if t.ndim < 2:
        return t
    n = t.shape[-1]
    if n % total:
        raise g.Unsupported(f"context windows: per-token model time over {n} tokens does not split into {total} latent frames")
    return t.reshape(*t.shape[:-1], total, n // total).index_select(-2, idx.to(t.device)).flatten(-2)


class ContextWindowHook:
    """The sampler hook (module docstring); `length` / `overlap` in latent frames."""

    def __init__(self, length: int, overlap: int, schedule: str, fuse: str, anchor: bool, log: Any = None, *, clip: bool = True):
        self.clip = clip
        self.length, self.overlap, self.schedule, self.fuse, self.anchor = int(length), int(overlap), schedule, fuse, bool(anchor)
        self.log = log
        self._plans: dict[int, list[Window]] = {}
        self.cut = False  # whether a clip was longer than one window

    def idle(self) -> str | None:
        if not self.clip:
            return "they cut a long clip into pieces, and this model makes no clip (Tiled upscale works on large pictures piece by piece)"
        return None if self.cut else "the clip is no longer than one window. They act on longer clips."

    def windows(self, total: int) -> list[Window]:
        if total not in self._plans:
            self._plans[total] = plan(total, self.length, self.overlap, schedule=self.schedule, fuse=self.fuse, anchor=self.anchor)
            if self.log is not None and len(self._plans[total]) > 1:
                self.log.info("context windows: %d windows of %d latent frames over %d (overlap %d, %s, %s fuse%s)",
                              len(self._plans[total]), self.length, total, self.overlap, self.schedule, self.fuse,
                              ", causal anchor" if self.anchor else "")
        return self._plans[total]

    def model_call(self, call, x_in, t, sigma, rows, extra):
        if not isinstance(x_in, torch.Tensor):
            raise g.Unsupported("context windows take video latents [B, C, T, h, w], not joint audio-video latents")
        if x_in.ndim != 5:
            return call(x_in, t, sigma, rows, extra)
        total = int(x_in.shape[2])
        windows = self.windows(total)
        if len(windows) == 1:
            return call(x_in, t, sigma, rows, extra)
        self.cut = True
        acc: torch.Tensor | None = None
        weight = torch.zeros(total)
        out_dtype = None
        for w in windows:
            frames = ([w.anchor] if w.anchor is not None else []) + list(w.frames)
            idx = torch.tensor(frames)
            cut = (x_in.index_select(2, idx.to(x_in.device)), _time(t, idx, total), sigma, _rows(rows, idx, frames, total),
                   None if extra is None else _cut(extra, idx, frames, total))
            try:
                pred = call(*cut)
            except g.UserError as err:  # the whole clip passed the model's own checks before
                raise g.Unsupported("Context windows cannot cut the other inputs of this model (the sound, the poses) with the clip: take the node out") from err
            if not isinstance(pred, torch.Tensor):
                raise g.Unsupported("context windows: the network returned per-part predictions")
            if w.anchor is not None:
                pred = pred[:, :, 1:]
            out_dtype = pred.dtype
            pred = pred.float().cpu()
            if acc is None:
                acc = torch.zeros(*pred.shape[:2], total, *pred.shape[3:])
            keep = torch.tensor(w.frames)
            acc.index_add_(2, keep, pred * w.weights.view(1, 1, -1, 1, 1))
            weight.index_add_(0, keep, w.weights)
        acc.div_(weight.view(1, 1, -1, 1, 1))
        return acc.to(x_in.device, out_dtype)


def latent_lengths(arch: str, window_frames: int, overlap_frames: int) -> tuple[int, int]:
    """(window, overlap) in latent frames for pixel-frame lengths, by the family's frames rule."""
    family = find_family(arch)
    layout = family.layout(arch) if family is not None else None
    if layout is not None and layout.kind == "av":
        layout = (layout.parts or {}).get("video", layout)
    length = vf.valid_latents(layout, vf.latent_frames(layout, vf.valid_frames(layout, window_frames)))
    rule = vf.rule_of(layout)
    overlap = 0 if overlap_frames <= 0 else max(1, round(overlap_frames * (rule.c if rule else 1) / (rule.a if rule else 1)))
    return length, min(overlap, max(0, length - 1))


def _factory(info: extensions.SampleInfo, params: dict) -> ContextWindowHook:
    family = find_family(info.arch)
    if family is not None and family.layout(info.arch).kind == "av":
        raise g.Unsupported(f"Context windows take a clip without sound, and {family.title} makes picture and sound in one latent: take the node out")
    length, overlap = latent_lengths(info.arch, int(params.get("window_frames", 81)), int(params.get("overlap_frames", 16)))
    log = getattr(info.ctx, "log", None)
    return ContextWindowHook(length, overlap, str(params.get("schedule", "uniform")), str(params.get("fuse", "pyramid")),
                             bool(params.get("causal_anchor", False)), log, clip=len(info.latent_shape) == 5)


extensions.register_hook(HOOK, _factory, title="Context windows")
