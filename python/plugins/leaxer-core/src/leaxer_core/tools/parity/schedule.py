"""Discrete (SD-family) noise schedules and the schedulers that turn them into sigma sequences.

Formulas: `scaled_linear` betas (sqrt-linear from 0.00085 to 0.012 over 1000 steps), sigma =
sqrt((1 - abar) / abar); zero-terminal-SNR per Lin et al. 2023 ("Common Diffusion Noise Schedules and
Sample Steps are Flawed"), with the final abar clamped to a tiny value so sigma_max stays finite;
timestep <-> sigma by linear interpolation in log-sigma (k-diffusion's `DiscreteSchedule`, MIT);
Karras et al. 2022 rho-schedule.
"""

from __future__ import annotations

import math

import torch

# Final abar used for zero-terminal-SNR schedules: sigma_max = sqrt((1 - a) / a) ~= 4518.9.
ZTSNR_FINAL_ALPHA_BAR = 4.8973451890853435e-08


def scaled_linear_alphas_cumprod(n: int = 1000, beta_start: float = 0.00085, beta_end: float = 0.012) -> torch.Tensor:
    betas = torch.linspace(beta_start**0.5, beta_end**0.5, n, dtype=torch.float64) ** 2
    return torch.cumprod(1.0 - betas, dim=0)


def rescale_zero_terminal_snr(alphas_cumprod: torch.Tensor) -> torch.Tensor:
    """Shift and scale sqrt(abar) so the last step has SNR 0, then clamp it to a tiny positive abar."""
    s = alphas_cumprod.sqrt()
    s0, s_last = s[0].clone(), s[-1].clone()
    s = (s - s_last) * (s0 / (s0 - s_last))
    out = s**2
    out[-1] = ZTSNR_FINAL_ALPHA_BAR
    return out


class DiscreteSchedule:
    """Sigma table of a discrete-time model and the continuous timestep <-> sigma maps."""

    def __init__(self, *, ztsnr: bool = False, n: int = 1000):
        ac = scaled_linear_alphas_cumprod(n)
        if ztsnr:
            ac = rescale_zero_terminal_snr(ac)
        self.alphas_cumprod = ac
        sigmas = ((1.0 - ac) / ac) ** 0.5
        self.sigmas = sigmas.float()
        self.log_sigmas = sigmas.log().float()

    @property
    def sigma_min(self) -> torch.Tensor:
        return self.sigmas[0]

    @property
    def sigma_max(self) -> torch.Tensor:
        return self.sigmas[-1]

    def t(self, sigma: torch.Tensor) -> torch.Tensor:
        """Continuous timestep for `sigma` by interpolation over log-sigma."""
        log_sigma = sigma.float().log().to(self.log_sigmas.device)
        dists = log_sigma - self.log_sigmas[:, None]
        low = dists.ge(0).cumsum(dim=0).argmax(dim=0).clamp(max=self.log_sigmas.shape[0] - 2)
        high = low + 1
        lo, hi = self.log_sigmas[low], self.log_sigmas[high]
        w = ((lo - log_sigma) / (lo - hi)).clamp(0, 1)
        return ((1 - w) * low + w * high).view(sigma.shape)

    def sigma(self, t: torch.Tensor) -> torch.Tensor:
        """Sigma at continuous timestep `t` (inverse of `t`)."""
        t = t.float()
        low, high, w = t.floor().long(), t.ceil().long(), t.frac()
        log_sigma = (1 - w) * self.log_sigmas[low] + w * self.log_sigmas[high]
        return log_sigma.exp()


def append_zero(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([x, x.new_zeros([1])])


def normal_sigmas(schedule: DiscreteSchedule, steps: int) -> torch.Tensor:
    """Uniform in timestep from t(sigma_max) to t(sigma_min), then 0."""
    t = torch.linspace(float(schedule.t(schedule.sigma_max)), float(schedule.t(schedule.sigma_min)), steps)
    return append_zero(schedule.sigma(t))


def karras_sigmas(sigma_min: float, sigma_max: float, steps: int, rho: float = 7.0) -> torch.Tensor:
    """Karras et al. 2022: interpolate sigma^(1/rho) linearly, then 0."""
    ramp = torch.linspace(0, 1, steps, dtype=torch.float64)
    lo, hi = sigma_min ** (1 / rho), sigma_max ** (1 / rho)
    return append_zero(((hi + ramp * (lo - hi)) ** rho).float())


SCHEDULERS = ("normal", "karras")


def make_sigmas(schedule: DiscreteSchedule, scheduler: str, steps: int, denoise: float = 1.0) -> torch.Tensor:
    """Sigma sequence of `steps` steps ending in 0; `denoise < 1` keeps the last `steps` of a longer run."""
    if not 0.0 < denoise <= 1.0:
        raise ValueError("denoise must be in (0, 1]")
    total = steps if denoise >= 1.0 else int(round(steps / denoise))
    if scheduler == "normal":
        sigmas = normal_sigmas(schedule, total)
    elif scheduler == "karras":
        sigmas = karras_sigmas(float(schedule.sigma_min), float(schedule.sigma_max), total)
    else:
        raise ValueError(f"scheduler must be one of {SCHEDULERS}, got {scheduler!r}")
    return sigmas[-(steps + 1) :]


def ztsnr_sigma_max() -> float:
    return math.sqrt((1.0 - ZTSNR_FINAL_ALPHA_BAR) / ZTSNR_FINAL_ALPHA_BAR)
