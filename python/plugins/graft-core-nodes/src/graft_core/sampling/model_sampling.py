"""Model sampling objects: a model's sigma table, the maps between sigma, table index and model time,
and the conversions from model output to the x0 estimate (k-diffusion's denoiser wrappers, MIT).

Discrete (SD family): `scaled_linear` betas (sqrt-linear from 0.00085 to 0.012 over 1000 steps),
sigma = sqrt((1 - abar) / abar); zero-terminal-SNR per Lin et al. 2023 ("Common Diffusion Noise
Schedules and Sample Steps are Flawed") with the final abar clamped to a tiny value so sigma_max stays
finite; table index <-> sigma by linear interpolation in log-sigma. The model sees x / sqrt(sigma^2 + 1)
and the continuous timestep; eps: x0 = x - sigma * eps, v: x0 = x / (sigma^2 + 1) - sigma * v / sqrt(sigma^2 + 1).

Flow (FLUX): x_sigma = (1 - sigma) * x0 + sigma * noise, the model predicts the velocity, x0 = x - sigma * v
and takes timestep = sigma. The shift maps t in (0, 1] to sigma = e^mu / (e^mu + 1/t - 1), with mu linear
in image tokens (0.5 at 256 to 1.15 at 4096, tokens = h * w / 16^2 in pixels) for dev and no shift for
schnell, as in the reference implementation. The table holds 1000 shifted sigmas at t = (i + 1) / 1000.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from graft_core.sampling.space import FLOW, VE, Space

# Final abar used for zero-terminal-SNR schedules: sigma_max = sqrt((1 - a) / a) ~= 4518.9.
ZTSNR_FINAL_ALPHA_BAR = 4.8973451890853435e-08
BASE_TOKENS, MAX_TOKENS = 256, 4096
BASE_SHIFT, MAX_SHIFT = 0.5, 1.15
FLOW_TABLE = 1000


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


def image_tokens(width: int, height: int) -> int:
    return (height // 16) * (width // 16)


def resolution_mu(width: int, height: int, base_shift: float = BASE_SHIFT, max_shift: float = MAX_SHIFT) -> float:
    """`mu` for an image size: linear in image tokens through (256, base_shift) and (4096, max_shift)."""
    slope = (max_shift - base_shift) / (MAX_TOKENS - BASE_TOKENS)
    return base_shift + slope * (image_tokens(width, height) - BASE_TOKENS)


def time_shift(mu: float, t: torch.Tensor) -> torch.Tensor:
    """`e^mu / (e^mu + (1/t - 1))`, with t = 0 mapped to 0 (float64)."""
    t = t.double()
    shifted = math.exp(mu) / (math.exp(mu) + (1.0 / t.clamp_min(1e-12) - 1.0))
    return torch.where(t > 0, shifted, torch.zeros_like(t))


class ModelSampling:
    """The shared surface: an ascending sigma table, index <-> sigma, model input and output maps."""

    space: Space = VE
    table: torch.Tensor  # ascending float32 sigmas

    @property
    def sigma_min(self) -> torch.Tensor:
        return self.table[0]

    @property
    def sigma_max(self) -> torch.Tensor:
        return self.table[-1]

    def index(self, sigma: torch.Tensor) -> torch.Tensor:  # continuous table index
        raise NotImplementedError

    def sigma_at(self, index: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def percent_index(self, t: float) -> float:
        """The continuous table index of model time `t` in (0, 1)."""
        raise NotImplementedError

    def partial_sigma_max(self) -> float:
        """The top of the karras and exponential curves that a partial-denoise run is cut from."""
        return float(self.sigma_max)

    def percent_to_sigma(self, percent: float) -> float:
        """The sigma at `percent` of the schedule in model time (start / end windows): p <= 0 is +inf (active from the
        first step), p >= 1 is 0 (to the end); otherwise the sigma at time `t = 1 - p` (discrete: continuous table index
        `t * (n - 1)` with log-sigma interpolation; flow: the shifted sigma at `t`, shift included)."""
        p = float(percent)
        if p <= 0.0:
            return math.inf
        if p >= 1.0:
            return 0.0
        return float(self.sigma_at(torch.tensor(self.percent_index(1.0 - p), dtype=torch.float64)))

    def c_in(self, sigma: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def model_time(self, sigma: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def to_x0(self, pred: torch.Tensor, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def from_x0(self, x0: torch.Tensor, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """The native prediction that `to_x0` maps to `x0`."""
        raise NotImplementedError

    def noised(self, x0: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def start(self, latent: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor, *, full: bool) -> torch.Tensor:
        """The sampler's first input: `latent` noised to `sigma`."""
        return self.noised(latent, noise, sigma)


class DiscreteSchedule(ModelSampling):
    """Discrete-time SD-family model: eps or v prediction, optionally zero-terminal-SNR."""

    def __init__(self, *, ztsnr: bool = False, prediction: str = "eps", n: int = 1000):
        if prediction not in ("eps", "v"):
            raise ValueError(f"prediction must be eps or v, got {prediction!r}")
        ac = scaled_linear_alphas_cumprod(n)
        # A partial run's karras / exponential curve tops out at the sigma_max of the table without the rescale
        # (~14.61): cut from a curve to 4518.76, denoise 0.3 would start near sigma 10 and redraw the picture.
        self._partial_top = float((((1.0 - ac) / ac) ** 0.5).float()[-1])
        if ztsnr:
            ac = rescale_zero_terminal_snr(ac)
        self.prediction, self.ztsnr = prediction, ztsnr
        self.alphas_cumprod = ac
        sigmas = ((1.0 - ac) / ac) ** 0.5
        self.table = self.sigmas = sigmas.float()
        self.log_sigmas = sigmas.log().float()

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

    index, sigma_at = t, sigma

    def percent_index(self, t: float) -> float:
        return t * (len(self.table) - 1)

    def partial_sigma_max(self) -> float:
        return self._partial_top

    def c_in(self, sigma):
        return 1.0 / (sigma**2 + 1.0).sqrt()

    def model_time(self, sigma):
        return self.t(sigma.reshape(1).cpu()).reshape(())

    def to_x0(self, pred, x, sigma):
        if self.prediction == "eps":
            return x - sigma * pred
        return x / (sigma**2 + 1.0) - pred * sigma / (sigma**2 + 1.0).sqrt()

    def from_x0(self, x0, x, sigma):
        if self.prediction == "eps":
            return (x - x0) / sigma
        return (x / (sigma**2 + 1.0) - x0) * (sigma**2 + 1.0).sqrt() / sigma

    def noised(self, x0, noise, sigma):
        return x0 + noise * sigma

    def start(self, latent, noise, sigma, *, full):
        """From the top of the table the noise is scaled by sqrt(1 + sigma^2), so the model input has unit
        variance (this matters for zero-terminal-SNR, sigma_max ~ 4.5e3); otherwise by sigma."""
        scale = (1.0 + sigma**2).sqrt() if full else sigma
        return latent + noise * scale


class FlowSchedule(ModelSampling):
    """Rectified flow with an optional time shift `mu` (None = no shift)."""

    space = FLOW

    def __init__(self, mu: float | None, n: int = FLOW_TABLE):
        self.mu, self.n = mu, n
        self.table = self._shift(torch.arange(1, n + 1, dtype=torch.float64) / n).float()

    def _shift(self, t: torch.Tensor) -> torch.Tensor:
        return t.double() if self.mu is None else time_shift(self.mu, t)

    def unshift(self, sigma: torch.Tensor) -> torch.Tensor:
        """t for a sigma: the inverse of the shift, t = sigma / (sigma + e^mu (1 - sigma))."""
        s = sigma.double()
        return s if self.mu is None else s / (s + math.exp(self.mu) * (1.0 - s))

    def index(self, sigma):
        return (self.unshift(sigma) * self.n - 1.0).float()

    def sigma_at(self, index):
        return self._shift((index.double() + 1.0) / self.n).float()

    def percent_index(self, t: float) -> float:
        return t * self.n - 1.0

    def c_in(self, sigma):
        return torch.ones_like(sigma)

    def model_time(self, sigma):
        return sigma

    def to_x0(self, pred, x, sigma):
        return x - sigma * pred

    def from_x0(self, x0, x, sigma):
        return (x - x0) / sigma

    def noised(self, x0, noise, sigma):
        return (1.0 - sigma) * x0 + sigma * noise


@dataclass(frozen=True)
class SamplingSpec:
    """The `sampling` block of a model descriptor (node-catalog.md section 4.3)."""

    kind: str  # discrete | flow
    prediction: str = "eps"
    ztsnr: bool = False
    shift_mode: str = "dynamic"  # flow: dynamic | fixed | none
    base_shift: float = BASE_SHIFT
    max_shift: float = MAX_SHIFT
    mu: float | None = None  # fixed shift
    guidance: bool = False  # flow: the model embeds distilled guidance (dev)

    @classmethod
    def of(cls, descriptor: dict[str, Any], arch: str) -> SamplingSpec:
        """Read the descriptor's `sampling` block; without one the arch's family decides (`FamilySpec.sampling`:
        sdxl eps, flux1.schnell unshifted, other flux1 dynamic shift with guidance); an arch no family registered
        samples as a discrete eps model."""
        from graft_core.family.registry import SamplingDefaults, find_family

        block = descriptor.get("sampling") or {}
        family = find_family(arch)
        defaults = family.sampling(arch) if family is not None else SamplingDefaults(kind="discrete")
        kind = block.get("kind") or defaults.kind
        if kind == "discrete":
            return cls(kind, prediction=str(block.get("prediction", defaults.prediction if defaults.kind == "discrete" else "eps")),
                       ztsnr=bool(block.get("ztsnr", defaults.ztsnr)))
        if kind != "flow":
            raise ValueError(f"unknown sampling kind {kind!r}")
        flow = defaults.kind == "flow"
        shift = block.get("shift") or (dict(defaults.shift) if flow else {"mode": "dynamic"})
        return cls(
            "flow",
            shift_mode=str(shift.get("mode", "dynamic")),
            base_shift=float(shift.get("base_shift", BASE_SHIFT)),
            max_shift=float(shift.get("max_shift", MAX_SHIFT)),
            mu=None if shift.get("mu") is None else float(shift["mu"]),
            guidance=bool(block.get("guidance", defaults.guidance_embed if flow else True)),
        )

    def build(self, *, width: int, height: int) -> ModelSampling:
        """The model sampling object for an image of `width` x `height` pixels."""
        if self.kind == "discrete":
            return DiscreteSchedule(ztsnr=self.ztsnr, prediction=self.prediction)
        if self.shift_mode == "none":
            return FlowSchedule(None)
        if self.shift_mode == "fixed":
            if self.mu is None:
                raise ValueError("a fixed flow shift needs mu")
            return FlowSchedule(self.mu)
        return FlowSchedule(resolution_mu(width, height, self.base_shift, self.max_shift))
