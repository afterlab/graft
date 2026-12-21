"""The release's x0-prediction sampler (DreamTechAI/Direct3D-V3 `direct3d/schedulers/x0_prediction_sampler.py`, MIT).

Time runs from noise (t = 0) to data (t = 1) over `linspace(0, 1, steps + 1)`. At each time the network predicts the clean
SDF x0 (clamped to the clamp range), and the next state is x0 t' + (1 - t') noise with fresh noise. Guidance mixes in a
pass with an all-zero image context, x_u + s (x_c - x_u), where cfg_start < t < cfg_end (or t < cfg_end when cfg_start is
0); elsewhere the scale is 1, so that pass is skipped there (it would cancel out). Noise comes from one CPU generator, so
a seed gives the same draws on any card.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from graft_core.toolkit.sampling import cfg_mix

Model = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]  # (x [N, D], t [1], context [L, C]) -> x0


def guided(t: float, cfg: float, interval: tuple[float, float]) -> bool:
    low, high = interval
    return cfg > 1 and t < high and (low == 0 or t > low)


@torch.no_grad()
def sample_x0(model: Model, shape: tuple[int, int], context: torch.Tensor, generator: torch.Generator, *, steps: int, cfg: float,
              interval: tuple[float, float], clamp: tuple[float, float] = (-1.0, 1.0), device: torch.device | None = None,
              on_step: Callable[[int], None] | None = None) -> torch.Tensor:
    device = device or context.device
    x = torch.randn(shape, generator=generator, dtype=torch.float32).to(device)
    negative = torch.zeros_like(context) if cfg > 1 else None
    times = torch.linspace(0.0, 1.0, steps + 1).tolist()
    for i in range(steps):
        t, nxt = times[i], times[i + 1]
        tt = torch.tensor([t], device=device)
        out = model(x, tt, context).float()
        if negative is not None and guided(t, cfg, interval):
            neg = model(x, tt, negative).float()
            out = cfg_mix(out, neg, cfg)
        out = out.clamp(*clamp)
        noise = torch.randn(shape, generator=generator, dtype=torch.float32).to(device)
        x = out * nxt + (1 - nxt) * noise
        if on_step is not None:
            on_step(i)
    return x
