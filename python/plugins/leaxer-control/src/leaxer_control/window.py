"""The sigma window of a control: `start_percent` / `end_percent` of the schedule mapped to sigmas.

A control is active while the step's sigma lies in `[sigma(end), sigma(start)]`. Percent p maps to the
model sampling's sigma at time `1 - p` (the reference definition): discrete schedules at continuous table
index `(1 - p) * (n - 1)`, flow schedules at the shifted `t = 1 - p`; p <= 0 is +inf (always on from
the start) and p >= 1 is 0 (on to the end). `ModelSampling.percent_to_sigma` is used when the core pack
has it (requested from lane nodes); until then this local version computes the same thing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from leaxer_core.sampling.model_sampling import FlowSchedule, ModelSampling


def percent_to_sigma(ms: ModelSampling, percent: float) -> float:
    native = getattr(ms, "percent_to_sigma", None)
    if callable(native):
        return float(native(percent))
    if percent <= 0.0:
        return math.inf
    if percent >= 1.0:
        return 0.0
    t = 1.0 - float(percent)
    if isinstance(ms, FlowSchedule):
        index = t * ms.n - 1.0
    else:
        index = t * (len(ms.table) - 1)
    return float(ms.sigma_at(torch.tensor(index, dtype=torch.float64)))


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
