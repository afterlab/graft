"""The sigma window of a control: `start_percent` / `end_percent` of the schedule mapped to sigmas.

A control is active while the step's sigma lies in `[sigma(end), sigma(start)]`, with the core sampler's
`ModelSampling.percent_to_sigma` (p <= 0 is +inf: on from the first step; p >= 1 is 0: on to the end; otherwise the
sigma at model time `1 - p`, the reference definition).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from graft_core.sampling.model_sampling import ModelSampling


def percent_to_sigma(ms: ModelSampling, percent: float) -> float:
    return float(ms.percent_to_sigma(percent))


@dataclass(frozen=True)
class Window:
    high: float  # sigma at start_percent
    low: float  # sigma at end_percent

    @classmethod
    def of(cls, ms: ModelSampling, start_percent: float, end_percent: float) -> Window:
        return cls(percent_to_sigma(ms, start_percent), percent_to_sigma(ms, end_percent))

    def active(self, sigma: float | torch.Tensor) -> bool:
        s = float(sigma.reshape(-1)[0]) if torch.is_tensor(sigma) else float(sigma)
        return self.low <= s <= self.high
