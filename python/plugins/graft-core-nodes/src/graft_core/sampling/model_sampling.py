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

Flow shift modes (the descriptor's or family's `sampling.shift` block, `SamplingSpec`):

- `none`; `fixed` {mu}: the exponential shift above with a constant mu;
- `dynamic` {base_shift, max_shift, base_seq, max_seq, terminal}: mu linear in the latent's token count through
  (base_seq, base_shift) and (max_seq, max_shift) (FLUX.1: 256 -> 0.5, 4096 -> 1.15; Qwen-Image: 256 -> 0.5,
  8192 -> 0.9); `terminal` stretches the step schedule so its last non-zero sigma is that value (diffusers
  `shift_terminal`, Qwen-Image 0.02);
- `empirical` {fn: flux2}: FLUX.2's mu from the token count and the step count (`empirical_mu`);
- `shift` {shift}: the "sigma shift" of Wan and SD3, sigma = s t / (1 + (s - 1) t) (= the exponential shift with
  mu = ln s);
- `sigmas` {list}: a saved schedule (distilled models: Qwen-Image 2.1 Turbo, LTX distilled) that replaces the
  scheduler's (resampled linearly when the step count differs); the table is unshifted;
- `logit_normal` {mu, std, alpha, base_pixels}: sigma = sigmoid(mu + std * Phi^-1(t)), the logit-normal quantiles; with `alpha`
  the mean moves with the picture's size, mu + alpha * log(pixels / base_pixels) (Ideogram 4.6: 1.25 + 0.25 log(pixels / 512^2)).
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
SHIFT_MODES = ("none", "fixed", "dynamic", "empirical", "shift", "sigmas", "logit_normal")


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


def seq_mu(seq: int, base_shift: float = BASE_SHIFT, max_shift: float = MAX_SHIFT, base_seq: int = BASE_TOKENS,
           max_seq: int = MAX_TOKENS) -> float:
    """`mu` linear in the token count through (base_seq, base_shift) and (max_seq, max_shift)."""
    slope = (max_shift - base_shift) / (max_seq - base_seq)
    return base_shift + slope * (seq - base_seq)


def resolution_mu(width: int, height: int, base_shift: float = BASE_SHIFT, max_shift: float = MAX_SHIFT) -> float:
    """`mu` for an image size: linear in image tokens through (256, base_shift) and (4096, max_shift)."""
    return seq_mu(image_tokens(width, height), base_shift, max_shift)


def empirical_mu(seq: int, steps: int) -> float:
    """FLUX.2's mu for `seq` image tokens and `steps` steps (black-forest-labs/flux2 sampling.py, Apache-2.0): linear in
    the token count above 4300 tokens, otherwise interpolated in the step count between the fits for 10 and 200 steps."""
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if seq > 4300:
        return float(a2 * seq + b2)
    m_200, m_10 = a2 * seq + b2, a1 * seq + b1
    a = (m_200 - m_10) / 190.0
    return float(a * steps + (m_200 - 200.0 * a))


EMPIRICAL = {"flux2": empirical_mu}


def time_shift(mu: float, t: torch.Tensor) -> torch.Tensor:
    """`e^mu / (e^mu + (1/t - 1))`, with t = 0 mapped to 0 (float64)."""
    t = t.double()
    shifted = math.exp(mu) / (math.exp(mu) + (1.0 / t.clamp_min(1e-12) - 1.0))
    return torch.where(t > 0, shifted, torch.zeros_like(t))


class ModelSampling:
    """The shared surface: an ascending sigma table, index <-> sigma, model input and output maps."""

    space: Space = VE
    table: torch.Tensor  # ascending float32 sigmas
    seq: int | None = None  # the latent's token count it was built for (video, audio: `family.latent.token_count`), when known
    lead: ModelSampling | None = None  # a joint latent's other parts: the main part's (a schedule may follow it, `joint.parts_of`)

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
    """Rectified flow with an optional time shift `mu` (None = no shift), or the sigma shift `shift` (Wan, SD3), or
    logit-normal quantiles `logit_normal=(mu, std)`; `terminal` stretches step schedules to end at that sigma and
    `saved` is a schedule that replaces the scheduler's (module docstring)."""

    space = FLOW

    def __init__(self, mu: float | None, n: int = FLOW_TABLE, *, shift: float | None = None,
                 logit_normal: tuple[float, float] | None = None, terminal: float | None = None,
                 saved: list[float] | None = None):
        self.mu, self.n = mu, n
        self.sigma_shift, self.logit_normal, self.terminal = shift, logit_normal, terminal
        self.saved = None if saved is None else [float(s) for s in saved]
        self.table = self._shift(torch.arange(1, n + 1, dtype=torch.float64) / n).float()

    def _shift(self, t: torch.Tensor) -> torch.Tensor:
        if self.sigma_shift is not None:
            s, t = float(self.sigma_shift), t.double()
            return s * t / (1.0 + (s - 1.0) * t)
        if self.logit_normal is not None:
            mu, std = self.logit_normal
            t = t.double()
            out = torch.sigmoid(mu + std * torch.special.ndtri(t.clamp(0.0, 1.0)))
            return torch.where(t >= 1.0, torch.ones_like(t), torch.where(t <= 0.0, torch.zeros_like(t), out))
        return t.double() if self.mu is None else time_shift(self.mu, t)

    def unshift(self, sigma: torch.Tensor) -> torch.Tensor:
        """t for a sigma: the inverse of the shift, t = sigma / (sigma + e^mu (1 - sigma))."""
        s = sigma.double()
        if self.sigma_shift is not None:
            k = float(self.sigma_shift)
            return s / (k - (k - 1.0) * s)
        if self.logit_normal is not None:
            mu, std = self.logit_normal
            c = s.clamp(1e-12, 1.0 - 1e-12)
            return torch.special.ndtr(((c / (1.0 - c)).log() - mu) / std)
        return s if self.mu is None else s / (s + math.exp(self.mu) * (1.0 - s))

    def finish(self, sigmas: torch.Tensor) -> torch.Tensor:
        """A full step schedule (ending in 0) stretched so its last non-zero sigma is `terminal` (diffusers
        `stretch_shift_to_terminal`); unchanged without a terminal."""
        if self.terminal is None or len(sigmas) < 2:
            return sigmas
        body = sigmas[:-1].double()
        one_minus = 1.0 - body
        scale = one_minus[-1] / (1.0 - float(self.terminal))
        return torch.cat([(1.0 - one_minus / scale).to(sigmas.dtype), sigmas[-1:]])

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
    shift_mode: str = "dynamic"  # flow: SHIFT_MODES (module docstring)
    base_shift: float = BASE_SHIFT
    max_shift: float = MAX_SHIFT
    mu: float | None = None  # fixed shift
    guidance: bool = False  # flow: the model embeds distilled guidance (dev)
    base_seq: int = BASE_TOKENS  # dynamic
    max_seq: int = MAX_TOKENS
    terminal: float | None = None  # dynamic / shift: the last non-zero sigma of a step schedule
    shift: float | None = None  # shift: the sigma shift s
    empirical: str = "flux2"  # empirical: EMPIRICAL's function
    sigmas: tuple[float, ...] | None = None  # sigmas: the saved schedule
    std: float = 1.0  # logit_normal: mu is `mu` (default 0)
    alpha: float = 0.0  # logit_normal: the mean's shift per log of the pixel count against `base_pixels`
    base_pixels: int = 512 * 512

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
        mode = str(shift.get("mode", "dynamic"))
        if mode not in SHIFT_MODES:
            raise ValueError(f"unknown flow shift mode {mode!r} (one of {', '.join(SHIFT_MODES)})")
        saved = shift.get("list", shift.get("sigmas"))
        return cls(
            "flow",
            shift_mode=mode,
            base_shift=float(shift.get("base_shift", BASE_SHIFT)),
            max_shift=float(shift.get("max_shift", MAX_SHIFT)),
            mu=None if shift.get("mu") is None else float(shift["mu"]),
            guidance=bool(block.get("guidance", defaults.guidance_embed if flow else True)),
            base_seq=int(shift.get("base_seq", BASE_TOKENS)),
            max_seq=int(shift.get("max_seq", MAX_TOKENS)),
            terminal=None if shift.get("terminal") is None else float(shift["terminal"]),
            shift=None if shift.get("shift") is None else float(shift["shift"]),
            empirical=str(shift.get("fn", "flux2")),
            sigmas=None if saved is None else tuple(float(s) for s in saved),
            std=float(shift.get("std", 1.0)),
            alpha=float(shift.get("alpha", 0.0)),
            base_pixels=int(shift.get("base_pixels", 512 * 512)),
        )

    def build(self, *, width: int, height: int, seq: int | None = None, steps: int | None = None) -> ModelSampling:
        """The model sampling object for an image of `width` x `height` pixels, or a latent of `seq` tokens (video,
        audio: `family.latent.token_count`); `steps` is the run's step count (the empirical shift needs it)."""
        if self.kind == "discrete":
            return DiscreteSchedule(ztsnr=self.ztsnr, prediction=self.prediction)
        tokens = image_tokens(width, height) if seq is None else int(seq)
        ms = self._build(tokens, width, height, steps)
        ms.seq = None if seq is None else int(seq)
        return ms

    def _build(self, tokens: int, width: int, height: int, steps: int | None) -> ModelSampling:
        mode = self.shift_mode
        if mode == "none":
            return FlowSchedule(None)
        if mode == "fixed":
            if self.mu is None:
                raise ValueError("a fixed flow shift needs mu")
            return FlowSchedule(self.mu, terminal=self.terminal)
        if mode == "shift":
            if self.shift is None:
                raise ValueError("a sigma shift needs shift")
            return FlowSchedule(None, shift=self.shift, terminal=self.terminal)
        if mode == "sigmas":
            if not self.sigmas:
                raise ValueError("a saved flow schedule needs its list of sigmas")
            return FlowSchedule(None, saved=list(self.sigmas))
        if mode == "logit_normal":
            mu = 0.0 if self.mu is None else self.mu
            if self.alpha:
                mu += self.alpha * math.log(width * height / self.base_pixels)
            return FlowSchedule(None, logit_normal=(mu, self.std))
        if mode == "empirical":
            fn = EMPIRICAL.get(self.empirical)
            if fn is None:
                raise ValueError(f"unknown empirical shift {self.empirical!r} (one of {', '.join(EMPIRICAL)})")
            return FlowSchedule(fn(tokens, int(steps or 28)), terminal=self.terminal)
        return FlowSchedule(seq_mu(tokens, self.base_shift, self.max_shift, self.base_seq, self.max_seq), terminal=self.terminal)
