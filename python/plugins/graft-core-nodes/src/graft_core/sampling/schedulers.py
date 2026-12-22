"""Schedulers: sigma sequences from a model's sigma table, each ending in 0.

normal (uniform in table index), sgm_uniform (uniform over steps + 1 points, last dropped), simple
(strided picks from the table), karras (Karras et al. 2022, rho = 7), exponential (log-uniform), beta
(table indices at the quantiles of Beta(0.6, 0.6), Lee et al. 2024, repeated indices dropped), ideogram_logit_normal
(Ideogram 4.6: the model's logit-normal quantiles at evenly spaced points, clamped to logSNR -15..18), uniform (the
model's shift of evenly spaced times t = linspace(1, 0, steps + 1): the release grid of SANA-Video 2.5's base model, and of
any model whose release steps that way), sana_video25_fewstep (SANA-Video 2.5's few-step model: its saved 8- and 4-step video
sigmas, shift 6 of 0.999 (1 - k / steps) for other counts; a part that follows the main one (`ms.lead`, the audio) takes the
main part's sigmas on the shared clock: unshifted by the video shift of the main part's token count, then its own shift).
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


def uniform(ms: ModelSampling, steps: int) -> torch.Tensor:
    """The sigmas at model times linspace(1, 0, steps + 1) (`ms.percent_index`): for a flow model its shift of those times
    exactly, ending in 0; for a discrete one the table positions at those times, then 0."""
    t = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)[:-1]
    return append_zero(torch.stack([ms.sigma_at(torch.tensor(ms.percent_index(float(v)), dtype=torch.float64)) for v in t]).float())


# SANA-Video 2.5 few-step (NVlabs/Sana diffusion/scheduler/sana_video25_sampler.py, Apache-2.0): the video sigmas the model was
# distilled on, the release's FEWSTEP_VIDEO_SIGMAS for 8 and 4 steps at its shift 6 (about shift_6 of the times 0.999 (1 - k / steps),
# which other step counts and a flow shift set on the model use). The audio follows on the shared clock: the inverse of a video shift
# log-linear in the video's latent tokens (3 at 4290 to 22.141101 at 41400, at most 18), then the audio's own shift.
SANA_FEWSTEP_SIGMAS = {
    8: (0.9998332262, 0.9765623182, 0.9471688271, 0.9088703563, 0.8568977118, 0.7823363063, 0.6663702130, 0.4612543286),
    4: (0.9998332262, 0.9471688271, 0.8568977118, 0.6663702130),
}
SANA_FEWSTEP_SHIFT = 6.0
SANA_SHIFT_TOKENS, SANA_SHIFT_RANGE, SANA_SHIFT_MAX = (4290, 41400), (3.0, 22.141101), 18.0


def sana_video_shift(tokens: int) -> float:
    """The video shift of the few-step model's shared clock for `tokens` video latent tokens."""
    (lo, hi), (a, b) = SANA_SHIFT_TOKENS, SANA_SHIFT_RANGE
    ratio = min(1.0, max(0.0, (int(tokens) - lo) / (hi - lo)))
    return min(math.exp(math.log(a) + (math.log(b) - math.log(a)) * ratio), SANA_SHIFT_MAX)


def _at(ms: ModelSampling, times: torch.Tensor) -> torch.Tensor:
    """The sigmas of model times `times` (0 stays 0), float64."""
    return torch.stack([ms.sigma_at(torch.tensor(ms.percent_index(float(t)), dtype=torch.float64)).double() if t > 0 else torch.zeros((), dtype=torch.float64)
                        for t in times])


def sana_video25_fewstep(ms: ModelSampling, steps: int) -> torch.Tensor:
    """SANA-Video 2.5 few-step (module docstring). A following part without the main part's token count is refused."""
    lead = getattr(ms, "lead", None)
    main = lead if lead is not None else ms
    if steps in SANA_FEWSTEP_SIGMAS and getattr(main, "sigma_shift", None) == SANA_FEWSTEP_SHIFT:
        video = torch.tensor((*SANA_FEWSTEP_SIGMAS[steps], 0.0), dtype=torch.float64)
    else:
        video = _at(main, append_zero(0.999 * (1.0 - torch.arange(steps, dtype=torch.float64) / steps)))
    if lead is None:
        return video.float()
    if getattr(lead, "seq", None) is None:
        raise ValueError("sana_video25_fewstep: the main part's token count is unknown")
    k = sana_video_shift(lead.seq)
    return _at(ms, video / (k - (k - 1.0) * video)).float()  # the inverse of the shift k, then the audio's shift


_BY_NAME = {"normal": normal, "karras": karras, "exponential": exponential, "sgm_uniform": sgm_uniform,
            "simple": simple, "beta": beta, "ideogram_logit_normal": ideogram_logit_normal,
            "uniform": uniform, "sana_video25_fewstep": sana_video25_fewstep}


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
SCHEDULERS = (*SCHEDULERS, *EXTRA_SCHEDULERS, "uniform", "sana_video25_fewstep")
