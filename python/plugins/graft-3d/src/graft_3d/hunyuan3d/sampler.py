"""Flow-matching Euler sampler with classifier-free guidance for the Hunyuan3D 2.1 DiT.

Flow time runs from noise to data over `linspace(0, 1, steps)` (with `noise_at_zero`; else from 1 to 0). The model
predicts the velocity at each time; one Euler step moves to the next time; the last prediction is not needed, so
`steps` model evaluations give `steps - 1` updates, as the release's schedule does. Guidance is
`v(neg) + g (v(cond) - v(neg))` with the negative tokens all zeros, both passes in one batch.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from graft_core.toolkit.sampling import cfg_mix

Model = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]  # (x, t [B] in 0..1, cond) -> v


def times(steps: int, noise_at_zero: bool = True) -> list[float]:
    seq = torch.linspace(0, 1, max(2, steps)).tolist()
    return seq if noise_at_zero else [1 - t for t in seq]


@torch.no_grad()
def sample(model: Model, noise: torch.Tensor, cond: torch.Tensor, *, steps: int, guidance: float, noise_at_zero: bool = True,
           on_step: Callable[[int, torch.Tensor], None] | None = None) -> torch.Tensor:
    x = noise.float()
    neg = torch.zeros_like(cond)
    ts = times(steps, noise_at_zero)
    b = x.shape[0]
    for i in range(len(ts) - 1):
        t, nxt = ts[i], ts[i + 1]
        if guidance == 1.0:
            v = model(x, torch.full((b,), t, device=x.device), cond).float()
        else:
            both = model(torch.cat([x, x]), torch.full((2 * b,), t, device=x.device), torch.cat([cond, neg])).float()
            pos, unc = both.chunk(2)
            v = cfg_mix(pos, unc, guidance)
        x = x + (nxt - t) * v
        if on_step is not None:
            on_step(i, x)
    return x
