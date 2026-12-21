"""Flow-matching Euler sampler with classifier-free guidance, a guidance interval and CFG rescale (ported from
microsoft/TRELLIS.2 `pipelines/samplers`, MIT; see SOURCE.md).

The model predicts the velocity `v` at time `t` (1 = noise, 0 = data); one step is `x <- x - (t - t_prev) v`. Times
are `linspace(1, 0, steps + 1)` warped by `rescale_t` (`t' = s t / (1 + (s - 1) t)`). Inside the guidance interval the
prediction is `g v(cond) + (1 - g) v(neg)`; with `guidance_rescale` > 0 the guided x0's standard deviation is pulled back
towards the conditional one. Outside the interval (and at `g` = 1) only the conditional pass runs.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

Model = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]  # (x_t, t * 1000 [B], cond) -> v


def times(steps: int, rescale_t: float) -> list[tuple[float, float]]:
    seq = np.linspace(1, 0, steps + 1)
    seq = rescale_t * seq / (1 + (rescale_t - 1) * seq)
    seq = seq.tolist()
    return [(seq[i], seq[i + 1]) for i in range(steps)]


def dense_std(x: torch.Tensor) -> torch.Tensor:
    return x.std(dim=list(range(1, x.ndim)), keepdim=True)


def sample(model: Model, noise: torch.Tensor, cond: torch.Tensor, neg_cond: torch.Tensor, *, batch: int, steps: int, guidance: float,
           guidance_rescale: float, interval: tuple[float, float], rescale_t: float, sigma_min: float = 1e-5,
           std: Callable[[torch.Tensor], torch.Tensor] = dense_std, on_step: Callable[[int], None] | None = None) -> torch.Tensor:
    """Run the sampler from `noise`; `batch` is the number of samples (the model time is repeated per sample), `std`
    the per-sample standard deviation (broadcastable to `x`), `on_step(i)` runs after every step (progress, cancel)."""
    x = noise

    def predict(x_t: torch.Tensor, t: float) -> torch.Tensor:
        tt = torch.full((batch,), 1000.0 * t, dtype=torch.float32, device=x_t.device)
        g = guidance if interval[0] <= t <= interval[1] else 1.0
        if g == 1:
            return model(x_t, tt, cond)
        if g == 0:
            return model(x_t, tt, neg_cond)
        pos = model(x_t, tt, cond)
        neg = model(x_t, tt, neg_cond)
        pred = g * pos + (1 - g) * neg  # the release's form of CFG: it rounds differently from both forms of `cfg_mix`
        if guidance_rescale > 0:
            scale = sigma_min + (1 - sigma_min) * t
            x0_pos = (1 - sigma_min) * x_t - scale * pos
            x0_cfg = (1 - sigma_min) * x_t - scale * pred
            x0_rescaled = x0_cfg * (std(x0_pos) / std(x0_cfg))
            x0 = guidance_rescale * x0_rescaled + (1 - guidance_rescale) * x0_cfg
            pred = ((1 - sigma_min) * x_t - x0) / scale
        return pred

    for i, (t, t_prev) in enumerate(times(steps, rescale_t)):
        x = x - (t - t_prev) * predict(x, t)
        if on_step is not None:
            on_step(i)
    return x
