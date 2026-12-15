"""Variation seed (G70): the run's initial noise spherically interpolated towards the noise of a second seed.

`strength` 0 builds no hook (the run is the base seed's exactly), 1 is the variation seed's noise. The interpolation is per
batch item over all of its values (slerp; nearly parallel noises fall back to a linear blend), with `strength` the share of
the result's amplitude that comes from the variation noise (sin(t * omega) / sin(omega) = strength): two noises are nearly
orthogonal, so a plain slerp at t = 0.15 already puts 23 % of the amplitude into new noise, which moves and turns the
subjects of an SDXL picture; at strength 0.15 here it is 15 %, a variation of the same composition. Noise of the sampler's own
steps (ancestral, SDE samplers) still comes from the base seed. Needs the sampler's `noise(noise, draw)` hook
(`sampling/run.py`).
"""

from __future__ import annotations

from typing import Any

import torch

HOOK = "variation_seed"


def slerp(a: torch.Tensor, b: torch.Tensor, strength: float, *, share: bool = False) -> torch.Tensor:
    """Spherical interpolation per batch item at `strength` (the slerp parameter t); with `share`, t is chosen so that
    `strength` is b's weight (sin(t * omega) / sin(omega)) instead."""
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
    t = torch.full_like(so, s)
    if share:  # b's weight sin(t * omega) / sin(omega) = s
        t = torch.where(near, t, torch.asin((s * so).clamp(-1.0, 1.0)) / omega.where(~near, torch.ones_like(omega)))
    wa = torch.where(near, 1.0 - t, torch.sin((1.0 - t) * omega) / so.where(~near, torch.ones_like(so)))
    wb = torch.where(near, t, torch.sin(t * omega) / so.where(~near, torch.ones_like(so)))
    return (wa * x + wb * y).reshape(a.shape).to(a.dtype)


class Variation:
    def __init__(self, info: Any, seed: int, strength: float):
        self.info, self.seed, self.strength = info, int(seed), float(strength)

    def noise(self, noise: torch.Tensor, draw: Any) -> torch.Tensor:
        other = draw(self.seed).to(noise.device, noise.dtype)
        self.info.ctx.log.info("variation seed %d at strength %g", self.seed, self.strength)
        return slerp(noise, other, self.strength, share=True)


def factory(info: Any, params: dict) -> Variation | None:
    strength = float(params.get("strength", 0.0))
    if strength <= 0.0:
        return None
    return Variation(info, int(params.get("seed", 0)), strength)
