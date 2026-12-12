"""The two noise spaces the samplers run in.

Samplers are written in the general data-prediction form of DPM-Solver++ (Lu et al. 2022): with
x = alpha * x0 + sigma * noise and lambda = log(alpha / sigma), one exponential-integrator step from
sigma to sigma' is x' = (sigma' / sigma) x - alpha' * expm1(-h) * x0 with h = lambda' - lambda. In the
variance-exploding space of the SD family alpha = 1 and the formulas are k-diffusion's (MIT); for rectified
flow alpha = 1 - sigma, which makes the same samplers exact for FLUX.

At sigma = 1 a flow latent is pure noise and lambda is -inf; `lam` evaluates it with alpha clamped to
1e-4 so multistep and SDE samplers stay finite on their first step.
"""

from __future__ import annotations

import torch

FLOW_ALPHA_FLOOR = 1e-4


class Space:
    """Variance exploding: x = x0 + sigma * noise."""

    name = "ve"

    def alpha(self, sigma: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(sigma)

    def lam(self, sigma: torch.Tensor) -> torch.Tensor:
        return -sigma.log()

    def sigma(self, lam: torch.Tensor) -> torch.Tensor:
        return (-lam).exp()


class FlowSpace(Space):
    """Rectified flow: x = (1 - sigma) * x0 + sigma * noise."""

    name = "flow"

    def alpha(self, sigma):
        return 1.0 - sigma

    def lam(self, sigma):
        return ((1.0 - sigma).clamp_min(FLOW_ALPHA_FLOOR) / sigma).log()

    def sigma(self, lam):
        return torch.sigmoid(-lam)


VE, FLOW = Space(), FlowSpace()
