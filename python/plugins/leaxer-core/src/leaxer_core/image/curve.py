"""Tone curves for ColorAdjust: control points evaluated as a monotone cubic (Fritsch-Carlson), sampled into a table."""

from __future__ import annotations

import json

import leaxer as lx
import torch

TABLE = 1024
MAX_POINTS = 64
CHANNELS = ("master", "r", "g", "b")


def _points(raw: object, channel: str) -> list[tuple[float, float]]:
    if not isinstance(raw, list) or not 2 <= len(raw) <= MAX_POINTS:
        raise lx.UserError(f"curve {channel!r} needs between 2 and {MAX_POINTS} points")
    pts = []
    for p in raw:
        if not (isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in p)):
            raise lx.UserError(f"curve {channel!r}: a point is [x, y] with both in 0..1, got {p!r}")
        x, y = float(p[0]), float(p[1])
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise lx.UserError(f"curve {channel!r}: point ({x}, {y}) is outside 0..1")
        pts.append((x, y))
    pts.sort()
    if any(b[0] <= a[0] for a, b in zip(pts, pts[1:])):
        raise lx.UserError(f"curve {channel!r}: two points share the same x")
    return pts


def parse_curve(text: str) -> dict[str, list[tuple[float, float]]]:
    """`""` is no curve; a JSON list of [x, y] points is the master curve; an object may hold master, r, g and b."""
    if not text or not text.strip():
        return {}
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise lx.UserError(f"the curve is not valid JSON: {exc}") from exc
    if isinstance(doc, list):
        doc = {"master": doc}
    if not isinstance(doc, dict) or not set(doc) <= set(CHANNELS):
        raise lx.UserError(f"a curve is a list of points or an object with keys from {list(CHANNELS)}")
    return {k: _points(v, k) for k, v in doc.items()}


def monotone_table(points: list[tuple[float, float]], n: int = TABLE) -> torch.Tensor:
    """Sample the monotone cubic Hermite interpolant through `points` at `n` evenly spaced inputs in 0..1.
    Outside the first and last point the curve stays flat."""
    xs = torch.tensor([p[0] for p in points], dtype=torch.float64)
    ys = torch.tensor([p[1] for p in points], dtype=torch.float64)
    h, delta = xs[1:] - xs[:-1], (ys[1:] - ys[:-1]) / (xs[1:] - xs[:-1])
    m = torch.zeros_like(xs)
    m[0], m[-1] = delta[0], delta[-1]
    for k in range(1, len(xs) - 1):
        m[k] = 0.0 if delta[k - 1] * delta[k] <= 0 else (delta[k - 1] + delta[k]) / 2
    for k in range(len(delta)):  # Fritsch-Carlson limiter keeps every segment monotone
        if delta[k] == 0:
            m[k] = m[k + 1] = 0.0
            continue
        a, b = m[k] / delta[k], m[k + 1] / delta[k]
        s = a * a + b * b
        if s > 9.0:
            t = 3.0 / s.sqrt()
            m[k], m[k + 1] = t * a * delta[k], t * b * delta[k]
    t = torch.linspace(0.0, 1.0, n, dtype=torch.float64)
    seg = (torch.searchsorted(xs, t, right=True) - 1).clamp(0, len(h) - 1)
    u = ((t - xs[seg]) / h[seg]).clamp(0.0, 1.0)
    u2, u3 = u * u, u * u * u
    y = ((2 * u3 - 3 * u2 + 1) * ys[seg] + (u3 - 2 * u2 + u) * h[seg] * m[seg]
         + (-2 * u3 + 3 * u2) * ys[seg + 1] + (u3 - u2) * h[seg] * m[seg + 1])
    y = torch.where(t < xs[0], ys[0], torch.where(t > xs[-1], ys[-1], y))
    return y.clamp(0.0, 1.0).float()


def apply_table(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Look `x` (any shape, 0..1) up in a sampled curve with linear interpolation."""
    table = table.to(x.device)
    pos = x.clamp(0.0, 1.0) * (table.numel() - 1)
    i0 = pos.floor().clamp(max=table.numel() - 2).long()
    frac = pos - i0
    return table[i0] * (1.0 - frac) + table[i0 + 1] * frac


def apply_curve(image: torch.Tensor, curves: dict[str, list[tuple[float, float]]]) -> torch.Tensor:
    """Master first, then each colour channel's own curve; `image` is `[..., 3]`."""
    if not curves:
        return image
    out = image
    if "master" in curves:
        out = apply_table(out, monotone_table(curves["master"]))
    if any(c in curves for c in "rgb"):
        out = torch.stack([apply_table(out[..., i], monotone_table(curves[c])) if c in curves else out[..., i]
                           for i, c in enumerate("rgb")], dim=-1)
    return out
