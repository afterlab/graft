"""Schedulers: sigma sequences from a model's sigma table, each ending in 0.

normal (uniform in table index), sgm_uniform (uniform over steps + 1 points, last dropped), simple
(strided picks from the table), karras (Karras et al. 2022, rho = 7), exponential (log-uniform), beta
(table indices at the quantiles of Beta(0.6, 0.6), Lee et al. 2024, repeated indices dropped), ideogram_logit_normal
(Ideogram 4.6: the model's logit-normal quantiles at evenly spaced points, clamped to logSNR -15..18).
`denoise < 1` builds round(steps / denoise) steps and keeps the last `steps`; its karras and exponential curves top
out at `ms.partial_sigma_max()`, which on zero-terminal-SNR models is the sigma_max without the rescale (14.61, not
4518.76), so a low-denoise pass starts at a low sigma as on other SDXL models. `discard_penultimate` (UniPC)
builds one step more and drops the second-to-last sigma before slicing.

A model sampling object with a saved schedule (`ms.saved`, flow shift mode `sigmas`) replaces the scheduler's: the
list itself for that many steps, else resampled linearly over its positions. `ms.finish(sigmas)` (flow `terminal`) runs
on the full schedule before the denoise cut.
"""

from __future__ import annotations

import math

import torch

from graft_core.sampling.model_sampling import ModelSampling

SCHEDULERS = ("normal", "karras", "exponential", "sgm_uniform", "simple", "beta", "ideogram_logit_normal")
LOGSNR_MIN, LOGSNR_MAX = -15.0, 18.0


def append_zero(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([x, x.new_zeros([1])])


def _index_range(ms: ModelSampling) -> tuple[float, float]:
    return float(ms.index(ms.sigma_max)), float(ms.index(ms.sigma_min))


def normal(ms: ModelSampling, steps: int) -> torch.Tensor:
    hi, lo = _index_range(ms)
    return append_zero(ms.sigma_at(torch.linspace(hi, lo, steps)))


def sgm_uniform(ms: ModelSampling, steps: int) -> torch.Tensor:
    hi, lo = _index_range(ms)
    return append_zero(ms.sigma_at(torch.linspace(hi, lo, steps + 1)[:-1]))


def simple(ms: ModelSampling, steps: int) -> torch.Tensor:
    n = len(ms.table)
    stride = n / steps
    return append_zero(torch.stack([ms.table[-(1 + int(k * stride))] for k in range(steps)]))


def karras_sigmas(sigma_min: float, sigma_max: float, steps: int, rho: float = 7.0) -> torch.Tensor:
    """Interpolate sigma^(1/rho) linearly, then 0."""
    ramp = torch.linspace(0, 1, steps, dtype=torch.float64)
    lo, hi = sigma_min ** (1 / rho), sigma_max ** (1 / rho)
    return append_zero(((hi + ramp * (lo - hi)) ** rho).float())


def karras(ms: ModelSampling, steps: int, top: float | None = None) -> torch.Tensor:
    return karras_sigmas(float(ms.sigma_min), float(ms.sigma_max) if top is None else top, steps)


def exponential(ms: ModelSampling, steps: int, top: float | None = None) -> torch.Tensor:
    top = float(ms.sigma_max) if top is None else top
    logs = torch.linspace(math.log(top), math.log(float(ms.sigma_min)), steps, dtype=torch.float64)
    return append_zero(logs.exp().float())


def beta(ms: ModelSampling, steps: int, a: float = 0.6, b: float = 0.6) -> torch.Tensor:
    from scipy.stats import beta as beta_dist

    last = len(ms.table) - 1
    quantiles = 1.0 - torch.arange(steps, dtype=torch.float64) / steps
    picks = [int(round(float(q) * last)) for q in beta_dist.ppf(quantiles.numpy(), a, b)]
    kept = [i for k, i in enumerate(picks) if k == 0 or i != picks[k - 1]]
    return append_zero(ms.table[kept])


def ideogram_logit_normal(ms: ModelSampling, steps: int) -> torch.Tensor:
    """Ideogram 4.6's schedule (diffusers `_logit_normal_sigmas`): at s = linspace(0, 1, steps + 1) the model time
    t = 1 - sigmoid(mu + std * Phi^-1(s)) clamped to logSNR -15..18, sigma = 1 - t reversed, the last dropped, then 0. mu and
    std are the model's logit-normal ones (a model without them: 0 and 1)."""
    mu, std = getattr(ms, "logit_normal", None) or (0.0, 1.0)
    s = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float64)
    t = 1.0 - torch.special.expit(mu + std * torch.special.ndtri(s))
    t = t.clamp(1.0 / (1.0 + math.exp(0.5 * LOGSNR_MAX)), 1.0 / (1.0 + math.exp(0.5 * LOGSNR_MIN)))
    return append_zero((1.0 - t).flip(0)[:-1].float())


_BY_NAME = {"normal": normal, "karras": karras, "exponential": exponential, "sgm_uniform": sgm_uniform,
            "simple": simple, "beta": beta, "ideogram_logit_normal": ideogram_logit_normal}


def saved_sigmas(saved: list[float], steps: int) -> torch.Tensor:
    """A saved schedule (without its final 0) as `steps` sigmas then 0: as it is for its own length, else linearly
    resampled over its positions."""
    src = torch.tensor([float(s) for s in saved if float(s) > 0.0], dtype=torch.float64)
    if len(src) == steps or len(src) < 2:
        return append_zero(src[:steps].float())
    pos = torch.linspace(0, len(src) - 1, steps, dtype=torch.float64)
    lo = pos.floor().long().clamp(max=len(src) - 2)
    w = pos - lo
    return append_zero(((1 - w) * src[lo] + w * src[lo + 1]).float())


def make_sigmas(ms: ModelSampling, scheduler: str, steps: int, denoise: float = 1.0, *,
                discard_penultimate: bool = False) -> torch.Tensor:
    """Sigma sequence of `steps` steps ending in 0; `denoise < 1` keeps the last `steps` of a longer run."""
    if scheduler not in _BY_NAME:
        raise ValueError(f"scheduler must be one of {SCHEDULERS}, got {scheduler!r}")
    if steps < 1:
        raise ValueError("steps must be at least 1")
    if not 0.0 < denoise <= 1.0:
        raise ValueError("denoise must be in (0, 1]")
    total = steps if denoise >= 1.0 else int(round(steps / denoise))
    n = total + int(discard_penultimate)
    saved = getattr(ms, "saved", None)
    if saved:
        sigmas = saved_sigmas(saved, n)
    elif denoise < 1.0 and scheduler in ("karras", "exponential"):
        sigmas = _BY_NAME[scheduler](ms, n, ms.partial_sigma_max())
    else:
        sigmas = _BY_NAME[scheduler](ms, n)
    finish = getattr(ms, "finish", None)
    if finish is not None:
        sigmas = finish(sigmas)
    if discard_penultimate and len(sigmas) > 2:
        sigmas = torch.cat([sigmas[:-2], sigmas[-1:]])
    return sigmas[-(steps + 1) :]


# Schedulers written in the SMX lane's sampling/ext/guiders/solvers.py (kl_optimal), registered here (seam).
from graft_core.sampling.ext.guiders.solvers import EXTRA_SCHEDULERS  # noqa: E402

_BY_NAME.update(EXTRA_SCHEDULERS)
SCHEDULERS = (*SCHEDULERS, *EXTRA_SCHEDULERS)
