"""Samplers in sigma space, the CPU noise source and the noise samplers draw while they run.

The update rules follow k-diffusion (Katherine Crowson, MIT licence,
https://github.com/crowsonkb/k-diffusion), the DPM-Solver++ paper (Lu et al. 2022), UniPC (Zhao et al.
2023, official code MIT), RES (Zhang et al. 2023) and ER-SDE-Solver (Cui et al. 2023), the last two written from
their papers' formulas. Every sampler drops its step's tensors before the next model call (only the history a
multistep rule needs stays alive). Every sampler has the signature
`sample(denoise, x, sigmas, *, noise=None, callback=None, space=VE, **opts)` where `denoise(x, sigma)`
returns the model's x0 estimate, `noise` is a `NoiseSource` and `callback(i, x, x0)` runs after each
model call of step `i`. The multistep and SDE samplers are written in the general alpha / sigma form
(see `space.py`), so they are exact for flow models as well; Euler and DDIM are the same update in both
spaces.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable

import torch

import graft as g

from graft_core import owners
from graft_core.sampling.space import FLOW, VE, Space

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
        del denoised, d  # nothing of this step stays alive through the next model call
    return x


@torch.no_grad()
def sample_euler_ancestral(denoise: Denoise, x, sigmas, *, noise: NoiseSource, callback: Callback = None,
                           space: Space = VE, eta: float = 1.0, s_noise: float = 1.0, mixed: bool = False,
                           settle: Callable[[torch.Tensor], torch.Tensor] | None = None):
    """Euler down to sigma_down, then fresh noise up to sigma_next. Flow models use the rectified-flow
    variant: Euler to sigma_down = sigma_next * (1 + (sigma_next / sigma - 1) * eta), rescale by
    alpha_next / alpha_down and add noise so the total noise level is sigma_next again.
    `mixed` writes that flow step as the LTX-2 release does (diffusers' `LTXEulerAncestralRFScheduler`), a mix of x and x0 instead of x plus
    a step along d: the same but for the rounding. `settle(x)` is applied after every step (what a network wants held there)."""
    fl = sigmas.tolist()
    for i in range(len(sigmas) - 1):
        s, s1 = sigmas[i], sigmas[i + 1]
        denoised = denoise(x, s)
        if callback:
            callback(i, x, denoised)
        d = (x - denoised) / s
        if fl[i + 1] == 0:
            x = x + d * (s1 - s)
        elif space is FLOW:
            down = s1 * (1.0 + (s1 / s - 1.0) * eta)
            a1, a_down = 1.0 - s1, 1.0 - down
            if mixed:
                r = down / s
                renoise = (s1**2 - down**2 * a1**2 / (a_down**2 + 1e-12)).clamp_min(0.0).sqrt()
                x = (a1 / (a_down + 1e-12)) * (r * x + (1.0 - r) * (x - s * d)) + noise.ancestral() * renoise * s_noise
            else:
                renoise = (s1**2 - down**2 * a1**2 / a_down**2).clamp_min(0.0).sqrt()
                x = (a1 / a_down) * (x + d * (down - s)) + noise.ancestral() * renoise * s_noise
        else:
            up = torch.minimum(s1, eta * (s1**2 * (s**2 - s1**2) / s**2).sqrt())
            down = (s1**2 - up**2).sqrt()
            x = x + d * (down - s) + noise.ancestral() * up * s_noise
        if settle is not None:
            x = settle(x)
        del denoised, d
    return x


@torch.no_grad()
def sample_dpmpp_2m(denoise: Denoise, x, sigmas, *, noise=None, callback: Callback = None, space: Space = VE):
    """DPM-Solver++(2M): second-order multistep in log-SNR time."""
    fl = sigmas.tolist()  # zero tests on a CPU list, not the device
    old_denoised, h_last = None, None
    for i in range(len(sigmas) - 1):
        denoised = denoise(x, sigmas[i])
        if callback:
            callback(i, x, denoised)
        if fl[i + 1] == 0:
            x = denoised
        else:
            h, ratio, a1 = _step_terms(space, sigmas[i], sigmas[i + 1])
            d = denoised
            if old_denoised is not None:
                r = h_last / h
                d = (1 + 1 / (2 * r)) * denoised - (1 / (2 * r)) * old_denoised
            x = ratio * x - a1 * (-h).expm1() * d
            h_last = h
            del d
        old_denoised = denoised
        del denoised
    return x


@torch.no_grad()
def sample_dpmpp_2m_sde(denoise: Denoise, x, sigmas, *, noise: NoiseSource, callback: Callback = None,
                        space: Space = VE, eta: float = 1.0, s_noise: float = 1.0):
    """DPM-Solver++(2M) SDE, midpoint variant, with Brownian-tree noise."""
    fl = sigmas.tolist()  # zero tests on a CPU list, not the device
    old_denoised, h_last = None, None
    for i in range(len(sigmas) - 1):
        denoised = denoise(x, sigmas[i])
        if callback:
            callback(i, x, denoised)
        if fl[i + 1] == 0:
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
        del denoised
    return x


@torch.no_grad()
def sample_dpmpp_sde(denoise: Denoise, x, sigmas, *, noise: NoiseSource, callback: Callback = None,
                     space: Space = VE, eta: float = 1.0, s_noise: float = 1.0, r: float = 0.5):
    """DPM-Solver++ SDE with two stages per step (the second at log-SNR fraction `r`): an SDE step to
    the intermediate sigma, a second model call there, then the full step with the blended x0."""
    fl = sigmas.tolist()
    for i in range(len(sigmas) - 1):
        s, s1 = sigmas[i], sigmas[i + 1]
        denoised = denoise(x, s)
        if callback:
            callback(i, x, denoised)
        if fl[i + 1] == 0:
            x = denoised
            continue
        h, ratio, a1 = _step_terms(space, s, s1)
        s_mid = space.sigma(space.lam(s) + r * h)
        a_mid = space.alpha(s_mid)
        x_mid = (s_mid / s) * (-r * h * eta).exp() * x + a_mid * (-r * h * (eta + 1)).expm1().neg() * denoised
        if eta:
            x_mid = x_mid + noise.brownian(s, s_mid) * s_mid * (-2 * r * h * eta).expm1().neg().sqrt() * s_noise
        denoised_mid = denoise(x_mid, s_mid)
        del x_mid
        fac = 1 / (2 * r)
        blended = (1 - fac) * denoised + fac * denoised_mid
        del denoised, denoised_mid
        x = ratio * (-h * eta).exp() * x + a1 * (-h * (eta + 1)).expm1().neg() * blended
        if eta:
            x = x + noise.brownian(s, s1) * s1 * (-2 * h * eta).expm1().neg().sqrt() * s_noise
        del blended
    return x


@torch.no_grad()
def sample_dpmpp_3m_sde(denoise: Denoise, x, sigmas, *, noise: NoiseSource, callback: Callback = None,
                        space: Space = VE, eta: float = 1.0, s_noise: float = 1.0):
    """DPM-Solver++(3M) SDE: third-order multistep with Brownian-tree noise."""
    d_1 = d_2 = None
    h_1 = h_2 = None
    fl = sigmas.tolist()
    for i in range(len(sigmas) - 1):
        s, s1 = sigmas[i], sigmas[i + 1]
        denoised = denoise(x, s)
        if callback:
            callback(i, x, denoised)
        h = None
        if fl[i + 1] == 0:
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
                del d1_0, d1_1, d1, d2
            elif h_1 is not None:
                x = x + a1 * phi_2 * (denoised - d_1) / (h_1 / h)
            if eta:
                x = x + noise.brownian(s, s1) * s1 * (-2 * h * eta).expm1().neg().sqrt() * s_noise
        d_1, d_2 = denoised, d_1
        h_1, h_2 = h, h_1
        del denoised
    return x


def _solve(rows: list[list[float]], rhs: list[float]) -> list[float]:
    return torch.linalg.solve(torch.tensor(rows, dtype=torch.float64), torch.tensor(rhs, dtype=torch.float64)).tolist()


UNI_PC_FINAL_SIGMA = 1e-3


@torch.no_grad()
def sample_uni_pc(denoise: Denoise, x, sigmas, *, noise=None, callback: Callback = None, space: Space = VE,
                  order: int | None = None, variant: str | None = None):
    """UniPC, data prediction: multistep predictor plus corrector of order up to `order`, lower orders for
    the first and last steps. The corrector uses the model output at the predicted point, which is also
    the next step's history, so it costs no extra model call. `variant` picks B(h): "bh1" (B(h) = -h) or
    "bh2" (B(h) = expm1(-h)). Defaults: order 3 and bh1 in the VE space, as in the established tools'
    `uni_pc`; order 2 and bh2 on flow models, as the releases sample (Wan's FlowUniPCMultistepScheduler). A flow
    run starts at sigma 1, where the first step is about 5 wide in log-SNR: bh1's corrector adds five times too
    much of the change in x0 there, which shows as streaks and burnt colours.
    A final sigma of 0 is solved as UNI_PC_FINAL_SIGMA: the last step is a predictor step to that sigma (no
    model call there) and the result is divided by its alpha. A non-zero final sigma (an end_step split with
    leftover noise) returns the latent at that sigma unscaled, ready for the next sampler. In the VE space callers
    drop the second-to-last scheduler sigma first (`drops_penultimate`)."""
    order = order or (2 if space is FLOW else 3)
    variant = variant or ("bh2" if space is FLOW else "bh1")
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
        del corr, base, x_pred, d1s, den
    return x


def _phi1(h: float) -> float:
    """phi_1(h) = (1 - e^-h) / h, the exponential integrator's first coefficient (h > 0)."""
    return -math.expm1(-h) / h


def _phi2(h: float) -> float:
    """phi_2(h) = (h - 1 + e^-h) / h^2."""
    return (h + math.expm1(-h)) / (h * h)


@torch.no_grad()
def sample_res_multistep(denoise: Denoise, x, sigmas, *, noise=None, callback: Callback = None, space: Space = VE):
    """RES multistep (Zhang et al. 2023, "Improved order analysis and design of exponential integrator for diffusion
    models"): the data-prediction exponential integrator x' = (sigma'/sigma) x + alpha' h (b1 x0_i + b2 x0_{i-1}) in
    log-SNR time with the exact phi coefficients of a linear x0 model through the last two steps, b1 = phi_1 + phi_2 / r,
    b2 = -phi_2 / r (r = h_prev / h); the first step is first order (DDIM), a final sigma of 0 returns x0."""
    fl = sigmas.tolist()
    lams = [float(space.lam(s)) for s in sigmas[:-1]]
    old_denoised, h_last = None, None
    for i in range(len(sigmas) - 1):
        denoised = denoise(x, sigmas[i])
        if callback:
            callback(i, x, denoised)
        if fl[i + 1] == 0:
            x = denoised
        else:
            h = float(space.lam(sigmas[i + 1])) - lams[i]
            ratio, a1 = fl[i + 1] / fl[i], float(space.alpha(sigmas[i + 1]))
            if old_denoised is None:
                x = ratio * x + (a1 * h * _phi1(h)) * denoised
            else:
                r = h_last / h
                b2 = -_phi2(h) / r
                b1 = _phi1(h) - b2
                x = ratio * x + (a1 * h * b1) * denoised + (a1 * h * b2) * old_denoised
            h_last = h
        old_denoised = denoised
        del denoised
    return x


def er_noise_scale(r: torch.Tensor) -> torch.Tensor:
    """The ER-SDE paper's noise scale function phi(r) = r (e^(r^0.3) + 10) (Cui et al. 2023); phi(r) = r is the ODE."""
    return r * (r.pow(0.3).exp() + 10.0)


ER_POINTS = 256


def _er_integrals(lo: float, hi: float) -> tuple[float, float]:
    """(int_lo^hi dr / phi(r), int_lo^hi (r - hi) / phi(r) dr) by the trapezoid rule in log r (float64)."""
    u = torch.linspace(math.log(lo), math.log(hi), ER_POINTS, dtype=torch.float64)
    r = u.exp()
    w = r / er_noise_scale(r)  # dr = r du
    return float(torch.trapezoid(w, u)), float(torch.trapezoid(w * (r - hi), u))


@torch.no_grad()
def sample_er_sde(denoise: Denoise, x, sigmas, *, noise: NoiseSource, callback: Callback = None, space: Space = VE,
                  s_noise: float = 1.0, max_stage: int = 3):
    """ER-SDE-Solver (Cui et al. 2023, "Elucidating the solution space of extended reverse-time SDE for diffusion
    models"), up to third order, with the paper's noise scale function `er_noise_scale`. In r = sigma / alpha (the
    VE time of x / alpha) a step from r_s to r_t is
    x_t/a_t = k x_s/a_s + (1 - k) x0 + (r_t - r_s + phi_t I1) x0' + ((r_t - r_s)^2 / 2 + phi_t I2) x0''
              + sqrt(r_t^2 - r_s^2 k^2) z,
    k = phi_t / phi_s, I1 = int dr / phi, I2 = int (r - r_s) / phi dr over [r_t, r_s] (Taylor terms integrated by parts),
    the x0 derivatives from divided differences of the last steps, z fresh Gaussian noise (seed + 1 generator).
    Flow models use alpha = 1 - sigma, floored like the log-SNR."""
    fl = sigmas.tolist()
    alphas = [max(float(space.alpha(s)), 1e-4) for s in sigmas]
    rs = [fl[i] / alphas[i] for i in range(len(fl))]
    old_denoised = old_d1 = None
    for i in range(len(sigmas) - 1):
        denoised = denoise(x, sigmas[i])
        if callback:
            callback(i, x, denoised)
        if fl[i + 1] == 0:
            x = denoised
            del denoised
            continue
        stage = min(max_stage, i + 1)
        r_s, r_t, a_s, a_t = rs[i], rs[i + 1], alphas[i], alphas[i + 1]
        phi_s, phi_t = (float(er_noise_scale(torch.tensor(v, dtype=torch.float64))) for v in (r_s, r_t))
        k = phi_t / phi_s
        x = (a_t / a_s * k) * x + (a_t * (1.0 - k)) * denoised
        d1 = None
        if stage >= 2 and old_denoised is not None:
            i1, i2 = _er_integrals(r_t, r_s)
            dt = r_t - r_s
            d1 = (denoised - old_denoised) / (r_s - rs[i - 1])
            x = x + (a_t * (dt + phi_t * i1)) * d1
            if stage >= 3 and old_d1 is not None:
                d2 = (d1 - old_d1) / ((r_s - rs[i - 2]) / 2.0)
                x = x + (a_t * (dt * dt / 2.0 + phi_t * i2)) * d2
                del d2
        if s_noise:
            spread = math.sqrt(max(r_t * r_t - r_s * r_s * k * k, 0.0))
            x = x + noise.ancestral() * (a_t * spread * s_noise)
        old_denoised, old_d1 = denoised, d1
        del denoised, d1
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
    "res_multistep": sample_res_multistep,
    "er_sde": sample_er_sde,
}
DETERMINISTIC = frozenset({"euler", "dpmpp_2m", "ddim", "uni_pc", "res_multistep"})
# Samplers whose schedule is built one step longer with the second-to-last sigma dropped.
DISCARD_PENULTIMATE = frozenset({"uni_pc"})


def drops_penultimate(sampler: str, space: Space) -> bool:
    """Whether the schedule is built one step longer and loses its second-to-last sigma (UniPC in the VE space; the flow
    releases run UniPC on the plain schedule)."""
    return sampler in DISCARD_PENULTIMATE and space is not FLOW


CALLS_PER_STEP = {"dpmpp_sde": 2}

# Samplers written in the SMX lane's sampling/ext/guiders/solvers.py (heun, lcm), registered here (seam).
from graft_core.sampling.ext.guiders.solvers import EXTRA_CALLS, EXTRA_DETERMINISTIC, EXTRA_SAMPLERS  # noqa: E402

SAMPLERS.update(EXTRA_SAMPLERS)
DETERMINISTIC = DETERMINISTIC | EXTRA_DETERMINISTIC
CALLS_PER_STEP.update(EXTRA_CALLS)


@torch.no_grad()
def sample_flow_renoise(denoise: Denoise, x, sigmas, *, noise: NoiseSource, callback: Callback = None, space: Space = FLOW,
                        eta: float = 0.6):
    """The stochastic flow update of SANA-Video 2.5's base sampler (NVlabs/Sana `sana_video25_sampler.py`, Apache-2.0): from sigma s to s',
    x0 = the model's clean estimate and eps = (x - (1 - s) x0) / s its noise estimate; eps = sqrt(1 - eta^2) eps + eta z with fresh noise z;
    x' = (1 - s') x0 + s' eps. The last step lands on x0. Flow models only."""
    if space is not FLOW:
        raise g.UserError("the sampler flow_renoise is for flow models (SANA-Video, FLUX, Wan, ...): pick another one for this model")
    n = len(sigmas) - 1
    keep = math.sqrt(1.0 - eta * eta)
    for i in range(n):
        s, s1 = sigmas[i], sigmas[i + 1]
        x0 = denoise(x, s)
        if callback:
            callback(i, x, x0)
        if i == n - 1:
            x = x0
        else:
            eps = (x - (1.0 - s) * x0) / s
            x = (1.0 - s1) * x0 + s1 * (keep * eps + eta * noise.ancestral())
        del x0
    return x


SAMPLERS["flow_renoise"] = sample_flow_renoise

# The samplers of plugins, "<plugin>/<name>": not in SAMPLERS, whose names are Graft's own and the choices its nodes declare.
_OF_PLUGINS: dict[str, Callable] = {}


def register_sampler(name: str, fn: Callable) -> None:
    """Offer `fn` in the sampler list of every node that has one (the Sampler, the tiled upscale). `name` is your plugin's name, a slash and a
    word: `"my.plugin/midpoint"`. Call it when the module is imported; `build-manifest` then writes the name into the manifest, where the app
    reads what it offers.

    `fn(denoise, x, sigmas, *, noise, callback, space)` returns the latent at the last sigma. `denoise(x, sigma)` runs the model and gives
    its estimate of the clean latent; `callback(i, x, x0)` once in every step `i` shows the preview and stops a cancelled run;
    `noise.ancestral()` draws fresh noise; `space` is `FLOW` for a flow model, and `space.alpha(sigma)` is the share of the picture in `x`.
    For a model that makes pictures and sound (MiniMax H3, LTX) `x` and the sigmas hold one tensor for each: plain arithmetic, torch functions
    and `sigmas.tolist()` work on them, and a single number of one part does not."""
    if not re.fullmatch(r"[a-z0-9_.-]+/[a-z0-9_]+", name):
        raise ValueError(f"a sampler is called by the plugin's name, a slash and a word in lower case (my.plugin/midpoint), not {name!r}")
    owners.claim("sampler", name, same=_OF_PLUGINS.get(name) is fn)
    _OF_PLUGINS[name] = fn


def find_sampler(name: str) -> Callable:
    """The sampler of this name, Graft's own or a plugin's."""
    if (fn := SAMPLERS.get(name) or _OF_PLUGINS.get(name)) is not None:
        return fn
    plugin, slash, _ = name.partition("/")
    if slash:
        raise g.UserError(f"the sampler {name} comes from the plugin {plugin}, which did not load beside this node: it is not installed or turned off, it failed "
                          "to load, or it runs in an environment of its own (graft env status says which)")
    raise g.UserError(f"sampler must be one of {[*SAMPLERS, *_OF_PLUGINS]}, got {name!r}")
