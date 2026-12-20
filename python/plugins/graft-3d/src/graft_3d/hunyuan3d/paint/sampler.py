"""DDIM (eta 0) with v-prediction on the zero-terminal-SNR scaled-linear schedule, trailing timesteps (the release's scheduler).

The schedule rescale follows Lin et al. 2023, "Common Diffusion Noise Schedules and Sample Steps are Flawed" (Algorithm 1).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from graft_core.toolkit.sampling import cfg_mix


def alphas_cumprod(cfg: dict[str, Any]) -> torch.Tensor:
    n = int(cfg["num_train_timesteps"])
    if cfg.get("beta_schedule", "scaled_linear") == "scaled_linear":
        betas = torch.linspace(float(cfg["beta_start"]) ** 0.5, float(cfg["beta_end"]) ** 0.5, n, dtype=torch.float64) ** 2
    else:
        betas = torch.linspace(float(cfg["beta_start"]), float(cfg["beta_end"]), n, dtype=torch.float64)
    ac = torch.cumprod(1.0 - betas, 0)
    if cfg.get("rescale_betas_zero_snr", False):
        s = ac.sqrt()
        s0, st = s[0].clone(), s[-1].clone()
        s = (s - st) * s0 / (s0 - st)
        ac = s**2
    return ac


def timesteps(cfg: dict[str, Any], steps: int) -> list[int]:
    n = int(cfg["num_train_timesteps"])
    if cfg.get("timestep_spacing", "trailing") == "trailing":
        ts = torch.round(torch.arange(n, 0, -n / steps, dtype=torch.float64)).long() - 1
    else:  # leading
        ratio = n // steps
        ts = (torch.arange(0, steps) * ratio).flip(0) + int(cfg.get("steps_offset", 0))
    return [int(t) for t in ts[:steps]]


def v_to_x0_eps(x: torch.Tensor, v: torch.Tensor, a: float) -> tuple[torch.Tensor, torch.Tensor]:
    sa, sb = a**0.5, (1.0 - a) ** 0.5
    return sa * x - sb * v, sa * v + sb * x


def noised(x0: torch.Tensor, noise: torch.Tensor, a: float) -> torch.Tensor:
    return a**0.5 * x0 + (1.0 - a) ** 0.5 * noise


def velocity(x0: torch.Tensor, noise: torch.Tensor, a: float) -> torch.Tensor:
    return a**0.5 * noise - (1.0 - a) ** 0.5 * x0


@torch.no_grad()
def sample(model: Callable[[torch.Tensor, int, bool], torch.Tensor], noise: torch.Tensor, cfg: dict[str, Any], *, steps: int,
           guidance: float, on_step: Callable[[int, torch.Tensor], None] | None = None) -> torch.Tensor:
    """Denoise `noise` [R, 4, h, w]. `model(x, t, positive)` returns the velocity of the positive or negative pass."""
    ac = alphas_cumprod(cfg)
    ts = timesteps(cfg, steps)
    n = int(cfg["num_train_timesteps"])
    final = 1.0 if cfg.get("set_alpha_to_one", True) else float(ac[0])
    x = noise.float()
    for i, t in enumerate(ts):
        a = float(ac[t])
        prev = t - n // steps
        a_prev = float(ac[prev]) if prev >= 0 else final
        v = model(x, t, True).float()
        if guidance != 1.0:
            v_neg = model(x, t, False).float()
            v = cfg_mix(v, v_neg, guidance)
        x0, eps = v_to_x0_eps(x, v, a)
        x = a_prev**0.5 * x0 + (1.0 - a_prev) ** 0.5 * eps
        if on_step is not None:
            on_step(i, x)
    return x
