"""Samplers in sigma space, the CPU noise source and the noise samplers draw while they run.

The update rules follow k-diffusion (Katherine Crowson, MIT licence,
https://github.com/crowsonkb/k-diffusion), the DPM-Solver++ paper (Lu et al. 2022) and UniPC (Zhao et al.
2023, official code MIT). Every sampler has the signature
`sample(denoise, x, sigmas, *, noise=None, callback=None, space=VE, **opts)` where `denoise(x, sigma)`
returns the model's x0 estimate, `noise` is a `NoiseSource` and `callback(i, x, x0)` runs after each
model call of step `i`. The multistep and SDE samplers are written in the general alpha / sigma form
(see `space.py`), so they are exact for flow models as well; Euler and DDIM are the same update in both
spaces.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from leaxer_core.sampling.space import FLOW, VE, Space

Denoise = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
Callback = Callable[[int, torch.Tensor, torch.Tensor], None] | None


def cpu_noise(seed: int, shape: tuple[int, ...], start_index: int = 0) -> torch.Tensor:
    """Initial noise: one CPU generator, float32, the batch drawn in order.

    Item `i` alone is reproduced by drawing and discarding `start_index` items first, so a batch and
    its items give identical tensors on every device.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    if start_index:
        torch.randn((start_index, *shape[1:]), generator=gen, dtype=torch.float32)
    return torch.randn(shape, generator=gen, dtype=torch.float32)


class BrownianTreeNoise:
    """Brownian-tree noise on the CPU (torchsde), deterministic in the seed and the sigma interval."""

    def __init__(self, x: torch.Tensor, sigma_min: float, sigma_max: float, seed: int):
        import torchsde

        self.device = x.device
        w0 = torch.zeros_like(x, device="cpu", dtype=torch.float32)
        t0, t1 = float(sigma_min), float(sigma_max)
        self.tree = torchsde.BrownianTree(t0, w0, t1, entropy=int(seed))

    def __call__(self, sigma: torch.Tensor, sigma_next: torch.Tensor) -> torch.Tensor:
        a, b = float(sigma), float(sigma_next)
        lo, hi, sign = (a, b, 1.0) if a < b else (b, a, -1.0)
        w = self.tree(lo, hi) * sign
        return (w / abs(b - a) ** 0.5).to(self.device)


class NoiseSource:
    """Noise drawn while sampling: ancestral steps from a CPU generator seeded `seed + 1` (one draw of
    x's shape per step, in order), SDE steps from a Brownian tree on the CPU seeded with `seed` over the
    run's sigma range. Both are created on first use."""

    def __init__(self, seed: int, x: torch.Tensor, sigmas: torch.Tensor):
        positive = sigmas[sigmas > 0]
        self.seed, self._like = int(seed), x
        self._range = (float(positive.min()), float(sigmas.max())) if len(positive) else (0.0, 1.0)
        self._gen: torch.Generator | None = None
        self._tree: BrownianTreeNoise | None = None

    def ancestral(self) -> torch.Tensor:
        if self._gen is None:
            self._gen = torch.Generator(device="cpu").manual_seed(self.seed + 1)
        return torch.randn(self._like.shape, generator=self._gen, dtype=torch.float32).to(self._like.device)

    def brownian(self, sigma: torch.Tensor, sigma_next: torch.Tensor) -> torch.Tensor:
        if self._tree is None:
            self._tree = BrownianTreeNoise(self._like, *self._range, self.seed)
        return self._tree(sigma, sigma_next)


def _step_terms(space: Space, s: torch.Tensor, s1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(h, sigma ratio, alpha at the target) of one step in log-SNR time."""
    return space.lam(s1) - space.lam(s), s1 / s, space.alpha(s1)


@torch.no_grad()
def sample_euler(denoise: Denoise, x, sigmas, *, noise=None, callback: Callback = None, space: Space = VE):
    """First-order ODE step: x += (x - x0) / sigma * (sigma_next - sigma) (also DDIM in both spaces)."""
    for i in range(len(sigmas) - 1):
        denoised = denoise(x, sigmas[i])
        if callback:
            callback(i, x, denoised)
        d = (x - denoised) / sigmas[i]
        x = x + d * (sigmas[i + 1] - sigmas[i])
    return x


@torch.no_grad()
def sample_euler_ancestral(denoise: Denoise, x, sigmas, *, noise: NoiseSource, callback: Callback = None,
                           space: Space = VE, eta: float = 1.0, s_noise: float = 1.0):
    """Euler down to sigma_down, then fresh noise up to sigma_next. Flow models use the rectified-flow
    variant: Euler to sigma_down = sigma_next * (1 + (sigma_next / sigma - 1) * eta), rescale by
    alpha_next / alpha_down and add noise so the total noise level is sigma_next again."""
    for i in range(len(sigmas) - 1):
        s, s1 = sigmas[i], sigmas[i + 1]
        denoised = denoise(x, s)
        if callback:
            callback(i, x, denoised)
        d = (x - denoised) / s
        if s1 == 0:
            x = x + d * (s1 - s)
        elif space is FLOW:
            down = s1 * (1.0 + (s1 / s - 1.0) * eta)
            a1, a_down = 1.0 - s1, 1.0 - down
            renoise = (s1**2 - down**2 * a1**2 / a_down**2).clamp_min(0.0).sqrt()
            x = (a1 / a_down) * (x + d * (down - s)) + noise.ancestral() * renoise * s_noise
        else:
            up = torch.minimum(s1, eta * (s1**2 * (s**2 - s1**2) / s**2).sqrt())
            down = (s1**2 - up**2).sqrt()
            x = x + d * (down - s) + noise.ancestral() * up * s_noise
    return x


@torch.no_grad()
def sample_dpmpp_2m(denoise: Denoise, x, sigmas, *, noise=None, callback: Callback = None, space: Space = VE):
    """DPM-Solver++(2M): second-order multistep in log-SNR time."""
    old_denoised, h_last = None, None
    for i in range(len(sigmas) - 1):
        denoised = denoise(x, sigmas[i])
        if callback:
            callback(i, x, denoised)
        if sigmas[i + 1] == 0:
            x = denoised
        else:
            h, ratio, a1 = _step_terms(space, sigmas[i], sigmas[i + 1])
            d = denoised
            if old_denoised is not None:
                r = h_last / h
                d = (1 + 1 / (2 * r)) * denoised - (1 / (2 * r)) * old_denoised
            x = ratio * x - a1 * (-h).expm1() * d
            h_last = h
        old_denoised = denoised
    return x


@torch.no_grad()
def sample_dpmpp_2m_sde(denoise: Denoise, x, sigmas, *, noise: NoiseSource, callback: Callback = None,
                        space: Space = VE, eta: float = 1.0, s_noise: float = 1.0):
    """DPM-Solver++(2M) SDE, midpoint variant, with Brownian-tree noise."""
    old_denoised, h_last = None, None
    for i in range(len(sigmas) - 1):
        denoised = denoise(x, sigmas[i])
        if callback:
            callback(i, x, denoised)
        if sigmas[i + 1] == 0:
            x = denoised
        else:
            h, ratio, a1 = _step_terms(space, sigmas[i], sigmas[i + 1])
            eta_h = eta * h
            x = ratio * (-eta_h).exp() * x + a1 * (-h - eta_h).expm1().neg() * denoised
            if old_denoised is not None:
                r = h_last / h
                x = x + a1 * 0.5 * (-h - eta_h).expm1().neg() * (1 / r) * (denoised - old_denoised)
            if eta:
                x = x + noise.brownian(sigmas[i], sigmas[i + 1]) * sigmas[i + 1] * (-2 * eta_h).expm1().neg().sqrt() * s_noise
            h_last = h
        old_denoised = denoised
    return x


@torch.no_grad()
def sample_dpmpp_sde(denoise: Denoise, x, sigmas, *, noise: NoiseSource, callback: Callback = None,
                     space: Space = VE, eta: float = 1.0, s_noise: float = 1.0, r: float = 0.5):
    """DPM-Solver++ SDE with two stages per step (the second at log-SNR fraction `r`): an SDE step to
    the intermediate sigma, a second model call there, then the full step with the blended x0."""
    for i in range(len(sigmas) - 1):
        s, s1 = sigmas[i], sigmas[i + 1]
        denoised = denoise(x, s)
        if callback:
            callback(i, x, denoised)
        if s1 == 0:
            x = denoised
            continue
        h, ratio, a1 = _step_terms(space, s, s1)
        s_mid = space.sigma(space.lam(s) + r * h)
        a_mid = space.alpha(s_mid)
        x_mid = (s_mid / s) * (-r * h * eta).exp() * x + a_mid * (-r * h * (eta + 1)).expm1().neg() * denoised
        if eta:
            x_mid = x_mid + noise.brownian(s, s_mid) * s_mid * (-2 * r * h * eta).expm1().neg().sqrt() * s_noise
        denoised_mid = denoise(x_mid, s_mid)
        fac = 1 / (2 * r)
        blended = (1 - fac) * denoised + fac * denoised_mid
        x = ratio * (-h * eta).exp() * x + a1 * (-h * (eta + 1)).expm1().neg() * blended
        if eta:
            x = x + noise.brownian(s, s1) * s1 * (-2 * h * eta).expm1().neg().sqrt() * s_noise
    return x


@torch.no_grad()
def sample_dpmpp_3m_sde(denoise: Denoise, x, sigmas, *, noise: NoiseSource, callback: Callback = None,
                        space: Space = VE, eta: float = 1.0, s_noise: float = 1.0):
    """DPM-Solver++(3M) SDE: third-order multistep with Brownian-tree noise."""
    d_1 = d_2 = None
    h_1 = h_2 = None
    for i in range(len(sigmas) - 1):
        s, s1 = sigmas[i], sigmas[i + 1]
        denoised = denoise(x, s)
        if callback:
            callback(i, x, denoised)
        h = None
        if s1 == 0:
            x = denoised
        else:
            h, ratio, a1 = _step_terms(space, s, s1)
            h_eta = h * (eta + 1)
            x = ratio * (-h * eta).exp() * x + a1 * (-h_eta).expm1().neg() * denoised
            phi_2 = h_eta.neg().expm1() / h_eta + 1
            if h_2 is not None:
                r0, r1 = h_1 / h, h_2 / h
                d1_0, d1_1 = (denoised - d_1) / r0, (d_1 - d_2) / r1
                d1 = d1_0 + (d1_0 - d1_1) * r0 / (r0 + r1)
                d2 = (d1_0 - d1_1) / (r0 + r1)
                phi_3 = phi_2 / h_eta - 0.5
                x = x + a1 * (phi_2 * d1 - phi_3 * d2)
            elif h_1 is not None:
                x = x + a1 * phi_2 * (denoised - d_1) / (h_1 / h)
            if eta:
                x = x + noise.brownian(s, s1) * s1 * (-2 * h * eta).expm1().neg().sqrt() * s_noise
        d_1, d_2 = denoised, d_1
        h_1, h_2 = h, h_1
    return x


def _solve(rows: list[list[float]], rhs: list[float]) -> list[float]:
    return torch.linalg.solve(torch.tensor(rows, dtype=torch.float64), torch.tensor(rhs, dtype=torch.float64)).tolist()


UNI_PC_FINAL_SIGMA = 1e-3


@torch.no_grad()
def sample_uni_pc(denoise: Denoise, x, sigmas, *, noise=None, callback: Callback = None, space: Space = VE, order: int = 3,
                  variant: str = "bh1"):
    """UniPC, data prediction: multistep predictor plus corrector of order up to `order`, lower orders for
    the first and last steps. The corrector uses the model output at the predicted point, which is also
    the next step's history, so it costs no extra model call. `variant` picks B(h): "bh1" (B(h) = -h, the
    default, as in the established tools' `uni_pc`) or "bh2" (B(h) = expm1(-h)). A final sigma of 0 is
    solved as UNI_PC_FINAL_SIGMA: the last step is a predictor step to that sigma (no model call there)
    and the result is divided by its alpha. A non-zero final sigma (an end_step split with leftover noise)
    returns the latent at that sigma unscaled, ready for the next sampler. Callers drop the second-to-last
    scheduler sigma first (`DISCARD_PENULTIMATE`)."""
    if variant not in ("bh1", "bh2"):
        raise ValueError(f"variant must be bh1 or bh2, got {variant!r}")
    sigmas = sigmas.clone()
    to_zero = bool(sigmas[-1] == 0)
    if to_zero:
        sigmas[-1] = UNI_PC_FINAL_SIGMA
    n = len(sigmas) - 1
    den = denoise(x, sigmas[0])
    if callback:
        callback(0, x, den)
    models, lams, prev_sigma = [den], [float(space.lam(sigmas[0]))], float(sigmas[0])
    for i in range(1, n + 1):
        k = min(order, i, n + 1 - i)
        s_t, lam_t, a_t = float(sigmas[i]), float(space.lam(sigmas[i])), float(space.alpha(sigmas[i]))
        h = lam_t - lams[-1]
        rks = [(lams[-(j + 1)] - lams[-1]) / h for j in range(1, k)]
        d1s = [(models[-(j + 1)] - models[-1]) / rk for j, rk in enumerate(rks, start=1)]
        rks.append(1.0)
        hh = -h
        h_phi_1 = math.expm1(hh)
        b_h = hh if variant == "bh1" else h_phi_1
        h_phi_k, fact, rows, b = h_phi_1 / hh - 1.0, 1, [], []
        for j in range(1, k + 1):
            rows.append([rk ** (j - 1) for rk in rks])
            b.append(h_phi_k * fact / b_h)
            fact *= j + 1
            h_phi_k = h_phi_k / hh - 1.0 / fact
        base = (s_t / prev_sigma) * x - a_t * h_phi_1 * models[-1]
        x_pred = base
        if k > 1:
            rhos_p = [0.5] if k == 2 else _solve([r[:-1] for r in rows[:-1]], b[:-1])
            x_pred = base - a_t * b_h * sum(rho * d for rho, d in zip(rhos_p, d1s))
        if i == n:
            return x_pred / a_t if to_zero else x_pred
        den = denoise(x_pred, sigmas[i])
        if callback:
            callback(i, x_pred, den)
        rhos_c = [0.5] if k == 1 else _solve(rows, b)
        corr = sum((rho * d for rho, d in zip(rhos_c[:-1], d1s)), torch.zeros_like(x)) + rhos_c[-1] * (den - models[-1])
        x = base - a_t * b_h * corr
        models, lams, prev_sigma = (models + [den])[-order:], (lams + [lam_t])[-order:], s_t
    return x


SAMPLERS = {
    "euler": sample_euler,
    "euler_ancestral": sample_euler_ancestral,
    "dpmpp_2m": sample_dpmpp_2m,
    "dpmpp_2m_sde": sample_dpmpp_2m_sde,
    "dpmpp_sde": sample_dpmpp_sde,
    "dpmpp_3m_sde": sample_dpmpp_3m_sde,
    "ddim": sample_euler,
    "uni_pc": sample_uni_pc,
}
DETERMINISTIC = frozenset({"euler", "dpmpp_2m", "ddim", "uni_pc"})
# Samplers whose schedule is built one step longer with the second-to-last sigma dropped.
DISCARD_PENULTIMATE = frozenset({"uni_pc"})
CALLS_PER_STEP = {"dpmpp_sde": 2}


def run_sampler(
    name: str,
    denoise: Denoise,
    sigmas: torch.Tensor,
    *,
    seed: int,
    shape: tuple[int, ...],
    device: torch.device | str,
    latent: torch.Tensor | None = None,
    callback: Callback = None,
) -> torch.Tensor:
    """SD-family gate helper: noise the start latent (pure noise when `latent` is None) and run sampler
    `name` over `sigmas`. From pure noise the first input is scaled by sqrt(1 + sigma_max^2), so it has
    unit variance after the model's input scaling (zero-terminal-SNR schedules start at ~4.5e3)."""
    if name not in SAMPLERS:
        raise ValueError(f"sampler must be one of {sorted(SAMPLERS)}, got {name!r}")
    sigmas = sigmas.to(device)
    n = cpu_noise(seed, shape).to(device)
    if latent is None:
        x = n * (1.0 + sigmas[0] ** 2).sqrt()
    else:
        x = latent.to(device) + n * sigmas[0]
    return SAMPLERS[name](denoise, x, sigmas, noise=NoiseSource(seed, x, sigmas), callback=callback)
