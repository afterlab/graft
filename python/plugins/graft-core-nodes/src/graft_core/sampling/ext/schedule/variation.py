"""Variation seed (G70): the run's initial noise spherically interpolated towards the noise of a second seed.

`strength` 0 builds no hook (the run is the base seed's exactly), 1 is the variation seed's noise. The interpolation is per
batch item over all of its values (slerp; nearly parallel noises fall back to a linear blend). Noise of the sampler's own
steps (ancestral, SDE samplers) still comes from the base seed. Needs the sampler's `noise(noise, draw)` hook
(`sampling/run.py`).
"""

from __future__ import annotations

from typing import Any

import torch

HOOK = "variation_seed"


def slerp(a: torch.Tensor, b: torch.Tensor, strength: float) -> torch.Tensor:
    s = float(strength)
    if s <= 0.0:
        return a
    if s >= 1.0:
        return b
    x, y = a.flatten(1).double(), b.flatten(1).double()
    dot = ((x * y).sum(1) / (x.norm(dim=1) * y.norm(dim=1)).clamp_min(1e-30)).clamp(-1.0, 1.0)
    omega = torch.acos(dot)[:, None]
    so = torch.sin(omega)
    near = so.abs() < 1e-6
    wa = torch.where(near, torch.full_like(so, 1.0 - s), torch.sin((1.0 - s) * omega) / so.where(~near, torch.ones_like(so)))
    wb = torch.where(near, torch.full_like(so, s), torch.sin(s * omega) / so.where(~near, torch.ones_like(so)))
    return (wa * x + wb * y).reshape(a.shape).to(a.dtype)


class Variation:
    def __init__(self, info: Any, seed: int, strength: float):
        self.info, self.seed, self.strength = info, int(seed), float(strength)

    def noise(self, noise: torch.Tensor, draw: Any) -> torch.Tensor:
        other = draw(self.seed).to(noise.device, noise.dtype)
        self.info.ctx.log.info("variation seed %d at strength %g", self.seed, self.strength)
        return slerp(noise, other, self.strength)


def factory(info: Any, params: dict) -> Variation | None:
    strength = float(params.get("strength", 0.0))
    if strength <= 0.0:
        return None
    return Variation(info, int(params.get("seed", 0)), strength)
