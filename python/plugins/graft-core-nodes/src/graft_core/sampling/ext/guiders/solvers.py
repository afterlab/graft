"""Samplers heun and lcm and the kl_optimal scheduler, written from their papers.

- heun: Karras et al. 2022 ("Elucidating the design space of diffusion-based generative models", Algorithm 1 without
  churn): an Euler step to the next sigma, a second model call there, and the step taken with the mean of both slopes;
  the last step (to sigma 0) is plain Euler. In both spaces dx/dsigma = (x - x0) / sigma, so it is exact for flow models
  as well.
- lcm: Luo et al. 2023 ("Latent consistency models", multistep sampling): the model's x0 estimate is taken as it is,
  then noised to the next sigma with fresh Gaussian noise (the ancestral generator, seed + 1).
- kl_optimal: Sabour et al. 2024 ("Align your steps", the KL-optimal schedule of its appendix):
  sigma_i = tan((1 - i / (n - 1)) atan(sigma_max) + i / (n - 1) atan(sigma_min)), then 0.

Signatures as in `sampling.samplers` / `sampling.schedulers`.
"""

from __future__ import annotations

import math
from typing import Any

import torch


@torch.no_grad()
def sample_heun(denoise, x, sigmas, *, noise=None, callback=None, space=None):
    """Heun's second-order ODE step (module docstring)."""
    fl = sigmas.tolist()
    for i in range(len(sigmas) - 1):
        s, s1 = sigmas[i], sigmas[i + 1]
        denoised = denoise(x, s)
        if callback:
            callback(i, x, denoised)
        d = (x - denoised) / s
        dt = s1 - s
        del denoised
        if fl[i + 1] == 0:
            x = x + d * dt
        else:
            x2 = x + d * dt
            d2 = (x2 - denoise(x2, s1)) / s1
            x = x + (d + d2) * (dt / 2)
            del x2, d2
        del d
    return x


@torch.no_grad()
def sample_lcm(denoise, x, sigmas, *, noise, callback=None, space=None):
    """Consistency-model multistep sampling (module docstring): x = alpha' x0 + sigma' z at every step but the last."""
    fl = sigmas.tolist()
    for i in range(len(sigmas) - 1):
        denoised = denoise(x, sigmas[i])
        if callback:
            callback(i, x, denoised)
        if fl[i + 1] == 0:
            x = denoised
        else:
            s1 = sigmas[i + 1]
            alpha = space.alpha(s1) if space is not None else 1.0
            x = alpha * denoised + s1 * noise.ancestral()
        del denoised
    return x


def kl_optimal(ms: Any, steps: int) -> torch.Tensor:
    """The KL-optimal schedule from sigma_max to sigma_min (module docstring), then 0."""
    hi, lo = math.atan(float(ms.sigma_max)), math.atan(float(ms.sigma_min))
    w = torch.linspace(0, 1, steps, dtype=torch.float64)
    sigmas = torch.tan((1.0 - w) * hi + w * lo).float()
    return torch.cat([sigmas, sigmas.new_zeros([1])])


EXTRA_SAMPLERS = {"heun": sample_heun, "lcm": sample_lcm}
EXTRA_DETERMINISTIC = frozenset({"heun"})
EXTRA_CALLS = {"heun": 2}
EXTRA_SCHEDULERS = {"kl_optimal": kl_optimal}
