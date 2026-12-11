"""Samplers in sigma space, the CPU noise source and the Brownian-tree noise of SDE samplers.

The update rules follow k-diffusion (Katherine Crowson, MIT licence,
https://github.com/crowsonkb/k-diffusion) and the DPM-Solver++ paper (Lu et al. 2022). Every sampler
has the signature `sample(denoise, x, sigmas, *, noise=None, callback=None)` where `denoise(x, sigma)`
returns the model's x0 estimate.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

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


@torch.no_grad()
def sample_euler(denoise: Denoise, x: torch.Tensor, sigmas: torch.Tensor, *, noise=None, callback: Callback = None):
    """First-order ODE step: x += (x - x0) / sigma * (sigma_next - sigma)."""
    for i in range(len(sigmas) - 1):
        denoised = denoise(x, sigmas[i])
        if callback:
            callback(i, x, denoised)
        d = (x - denoised) / sigmas[i]
        x = x + d * (sigmas[i + 1] - sigmas[i])
    return x


@torch.no_grad()
def sample_dpmpp_2m(denoise: Denoise, x: torch.Tensor, sigmas: torch.Tensor, *, noise=None, callback: Callback = None):
    """DPM-Solver++(2M): second-order multistep in log-sigma time."""
    old_denoised = None
    for i in range(len(sigmas) - 1):
        denoised = denoise(x, sigmas[i])
        if callback:
            callback(i, x, denoised)
        t, t_next = -sigmas[i].log(), -sigmas[i + 1].log()
        h = t_next - t
        ratio = sigmas[i + 1] / sigmas[i]
        if old_denoised is None or sigmas[i + 1] == 0:
            x = ratio * x - (-h).expm1() * denoised
        else:
            r = (t - (-sigmas[i - 1].log())) / h
            d = (1 + 1 / (2 * r)) * denoised - (1 / (2 * r)) * old_denoised
            x = ratio * x - (-h).expm1() * d
        old_denoised = denoised
    return x


@torch.no_grad()
def sample_dpmpp_2m_sde(
    denoise: Denoise,
    x: torch.Tensor,
    sigmas: torch.Tensor,
    *,
    noise: BrownianTreeNoise,
    callback: Callback = None,
    eta: float = 1.0,
    s_noise: float = 1.0,
):
    """DPM-Solver++(2M) SDE, midpoint variant, with Brownian-tree noise."""
    old_denoised, h_last = None, None
    for i in range(len(sigmas) - 1):
        denoised = denoise(x, sigmas[i])
        if callback:
            callback(i, x, denoised)
        if sigmas[i + 1] == 0:
            x = denoised
        else:
            t, s = -sigmas[i].log(), -sigmas[i + 1].log()
            h = s - t
            eta_h = eta * h
            x = sigmas[i + 1] / sigmas[i] * (-eta_h).exp() * x + (-h - eta_h).expm1().neg() * denoised
            if old_denoised is not None:
                r = h_last / h
                x = x + 0.5 * (-h - eta_h).expm1().neg() * (1 / r) * (denoised - old_denoised)
            if eta:
                x = x + noise(sigmas[i], sigmas[i + 1]) * sigmas[i + 1] * (-2 * eta_h).expm1().neg().sqrt() * s_noise
            h_last = h
        old_denoised = denoised
    return x


SAMPLERS = {"euler": sample_euler, "dpmpp_2m": sample_dpmpp_2m, "dpmpp_2m_sde": sample_dpmpp_2m_sde}
STOCHASTIC = {"dpmpp_2m_sde"}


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
    """Noise the start latent (pure noise when `latent` is None) and run sampler `name` over `sigmas`.

    From pure noise the first input is scaled by sqrt(1 + sigma_max^2) so it has unit variance after
    the model's input scaling, which matters for zero-terminal-SNR schedules (sigma_max ~ 4.5e3).
    """
    if name not in SAMPLERS:
        raise ValueError(f"sampler must be one of {sorted(SAMPLERS)}, got {name!r}")
    sigmas = sigmas.to(device)
    n = cpu_noise(seed, shape).to(device)
    if latent is None:
        x = n * (1.0 + sigmas[0] ** 2).sqrt()
    else:
        x = latent.to(device) + n * sigmas[0]
    extra = None
    if name in STOCHASTIC:
        positive = sigmas[sigmas > 0]
        extra = BrownianTreeNoise(x, float(positive.min()), float(sigmas.max()), seed)
    return SAMPLERS[name](denoise, x, sigmas, noise=extra, callback=callback)
