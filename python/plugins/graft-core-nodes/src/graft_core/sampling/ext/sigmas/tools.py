"""Sigma-list tools and the Detail Daemon schedule curve.

Sigma lists are 1-D float tensors. Flow families use t in [0, 1], discrete families sigmas; both must fall monotonically
and end at 0, except a list that was split (the head of a split ends at its split point, the tail starts there).

The Detail Daemon curve follows the published description of the technique: a bump over the sampling progress
[start, end] that rises from `start_offset` to `detail_amount` at `start + bias * (end - start)` and falls to
`end_offset`, optionally eased with a cosine (`smooth`) and shaped by `exponent`; `fade` scales it down. The network is told
sigma * (1 - adjustment): a positive amount makes it believe there is less noise, so it adds detail instead of removing it.
"""

from __future__ import annotations

import math

import torch


def validate(sigmas: torch.Tensor, *, split: bool = False) -> torch.Tensor:
    """Check a sigma list: 1-D, at least two values, finite, non-negative, strictly falling; ends at 0 unless `split`."""
    if sigmas.ndim != 1 or sigmas.numel() < 2:
        raise ValueError("sigmas must be a list of at least two values")
    if not torch.isfinite(sigmas).all() or (sigmas < 0).any():
        raise ValueError("sigmas must be finite and not negative")
    if (sigmas[1:] >= sigmas[:-1]).any():
        raise ValueError("sigmas must fall at every step")
    if not split and float(sigmas[-1]) != 0.0:
        raise ValueError("sigmas must end at 0")
    return sigmas


def parse(text: str) -> torch.Tensor:
    """Sigmas from text: numbers separated by commas, spaces or newlines. Validated as a whole list (ends at 0)."""
    parts = [p for p in text.replace(",", " ").split() if p]
    try:
        values = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"sigmas: not a number in {text!r}") from exc
    return validate(torch.tensor(values, dtype=torch.float32))


def split(sigmas: torch.Tensor, step: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a list at `step`: the head holds sigmas[: step + 1] and the tail sigmas[step:], sharing the split value."""
    n = sigmas.numel() - 1
    if not 1 <= step <= n - 1:
        raise ValueError(f"step must be between 1 and {n - 1} for a list of {n} steps, got {step}")
    return validate(sigmas[: step + 1], split=True), validate(sigmas[step:])


def multiply(sigmas: torch.Tensor, factor: float) -> torch.Tensor:
    """Scale every sigma (the final 0 stays 0)."""
    if not factor > 0:
        raise ValueError("factor must be above 0")
    return validate(sigmas * float(factor), split=float(sigmas[-1]) != 0.0)


def _ease(x: torch.Tensor, smooth: bool) -> torch.Tensor:
    return 0.5 - 0.5 * torch.cos(x * math.pi) if smooth else x


def detail_curve(steps: int, *, detail_amount: float, start: float = 0.2, end: float = 0.8, bias: float = 0.5,
                 exponent: float = 1.0, start_offset: float = 0.0, end_offset: float = 0.0, fade: float = 0.0,
                 smooth: bool = True) -> torch.Tensor:
    """The adjustment per step (float64, `steps` values): 0 outside [start, end] (or the offsets), `detail_amount` at the peak."""
    if steps < 1:
        raise ValueError("steps must be at least 1")
    if not (0.0 <= start <= end <= 1.0 and 0.0 <= bias <= 1.0):
        raise ValueError("start and end must satisfy 0 <= start <= end <= 1 and bias must be in [0, 1]")
    last = max(steps - 1, 1)
    mid = start + bias * (end - start)
    i0, im, i1 = (int(round(v * last)) for v in (start, mid, end))
    out = torch.zeros(steps, dtype=torch.float64)
    out[:i0] = start_offset
    out[i1 + 1 :] = end_offset
    up = _ease(torch.linspace(start_offset, 1.0, im - i0 + 1, dtype=torch.float64), smooth) ** exponent
    down = _ease(torch.linspace(1.0, end_offset, i1 - im + 1, dtype=torch.float64), smooth) ** exponent
    if bool(up.any()):
        up = up * (detail_amount - start_offset) + start_offset
    if bool(down.any()):
        down = down * (detail_amount - end_offset) + end_offset
    out[i0 : im + 1] = up
    out[im : i1 + 1] = down
    return out * (1.0 - fade)


def detailed_sigma(sigma: torch.Tensor, adjustment: float) -> torch.Tensor:
    """The sigma the network is told at a step: `sigma * (1 - adjustment)`; 0 adjustment returns the input tensor itself."""
    return sigma if adjustment == 0.0 else sigma * (1.0 - adjustment)
