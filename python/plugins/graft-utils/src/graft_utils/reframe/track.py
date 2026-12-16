"""The crop path: a subject point per frame from a mask batch, gaps bridged, smoothed in time, and the crop windows."""

from __future__ import annotations

import math

import torch

ASPECTS = {"9:16": (9, 16), "4:5": (4, 5), "1:1": (1, 1), "16:9": (16, 9), "3:4": (3, 4)}


def window_size(width: int, height: int, aspect: tuple[int, int], zoom: float) -> tuple[float, float]:
    """The largest window of the aspect inside width x height, shrunk by zoom (>= 1 is a tighter crop)."""
    a = aspect[0] / aspect[1]
    cw, ch = (width, width / a) if width / height < a else (height * a, height)
    z = max(float(zoom), 1.0)
    return cw / z, ch / z


def subject_points(masks: torch.Tensor | None, frames: int, *, threshold: float, follow: str) -> list[tuple[float, float] | None]:
    """Per frame the subject's centre as fractions (x, y) of the frame, or None where the mask is empty.
    A mask batch of one applies to every frame; a shorter batch holds its last mask; an empty batch finds nothing."""
    if masks is None or masks.shape[0] == 0 or masks.shape[1:].numel() == 0:
        return [None] * frames
    out: list[tuple[float, float] | None] = []
    cache: dict[int, tuple[float, float] | None] = {}
    for i in range(frames):
        k = min(i, masks.shape[0] - 1) if masks.shape[0] > 1 else 0
        if k not in cache:
            m = masks[k] > threshold
            if not bool(m.any()):
                cache[k] = None
            else:
                h, w = m.shape
                ys = torch.nonzero(m.any(dim=1)).flatten()
                xs = torch.nonzero(m.any(dim=0)).flatten()
                if follow == "box":
                    cx, cy = (xs[0] + xs[-1] + 1).item() / 2, (ys[0] + ys[-1] + 1).item() / 2
                else:
                    yy, xx = torch.nonzero(m, as_tuple=True)
                    cx, cy = xx.float().mean().item() + 0.5, yy.float().mean().item() + 0.5
                cache[k] = (cx / w, cy / h)
        out.append(cache[k])
    return out


def fill_gaps(points: list[tuple[float, float] | None]) -> tuple[list[tuple[float, float]], int]:
    """A position for every frame. Between two sightings the point moves evenly from the one to the other, so the window never
    jumps when the subject comes back somewhere else; before the first and after the last one it rests there; no subject at all =
    the centre."""
    known = [i for i, p in enumerate(points) if p is not None]
    if not known:
        return [(0.5, 0.5)] * len(points), len(points)
    out = []
    for i, p in enumerate(points):
        if p is None:
            before = max((k for k in known if k < i), default=known[0])
            after = min((k for k in known if k > i), default=known[-1])
            t = (i - before) / (after - before) if after > before else 0.0
            a, b = points[before], points[after]
            p = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
        out.append(p)
    return out, len(points) - len(known)


def _median(x: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0 or x.numel() < 3:
        return x
    p = torch.nn.functional.pad(x[None, None], (radius, radius), mode="replicate")[0, 0]
    return p.unfold(0, 2 * radius + 1, 1).median(dim=-1).values


def _gauss(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma < 0.3 or x.numel() < 2:
        return x
    r = max(1, int(math.ceil(3 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32) / sigma) ** 2)
    k /= k.sum()
    n = x.numel()
    # reflect padding needs r < n; replicate otherwise
    mode = "reflect" if r < n else "replicate"
    p = torch.nn.functional.pad(x[None, None], (r, r), mode=mode)
    return torch.nn.functional.conv1d(p, k[None, None])[0, 0]


def smooth(values: list[float], fps: float, seconds: float, max_speed: float = 0.0) -> torch.Tensor:
    """A 1-D camera track smoothed: a small median (drops detection jumps), then a Gaussian of `seconds` (sigma);
    max_speed (window-fractions per second, 0 = unlimited) caps how fast the camera may pan."""
    x = torch.tensor(values, dtype=torch.float32)
    x = _median(x, 2 if seconds > 0 else 0)
    x = _gauss(x, max(float(seconds), 0.0) * fps)
    if max_speed > 0 and x.numel() > 1:
        step = max_speed / max(fps, 1e-6)
        y = x.clone()
        for i in range(1, y.numel()):
            y[i] = y[i - 1] + (x[i] - y[i - 1]).clamp(-step, step)
        x = y
    return x


def crop_windows(points: list[tuple[float, float]], width: int, height: int, size: tuple[float, float], fps: float, *,
                 smoothing: float, max_speed: float = 0.0) -> torch.Tensor:
    """[F, 4] float (x0, y0, w, h) in pixels: the window centred on the smoothed subject, kept inside the frame."""
    cw, ch = size
    xs = smooth([p[0] * width for p in points], fps, smoothing, max_speed * cw)
    ys = smooth([p[1] * height for p in points], fps, smoothing, max_speed * ch)
    x0 = (xs - cw / 2).clamp(0.0, max(width - cw, 0.0))
    y0 = (ys - ch / 2).clamp(0.0, max(height - ch, 0.0))
    return torch.stack([x0, y0, torch.full_like(x0, cw), torch.full_like(x0, ch)], dim=1)
