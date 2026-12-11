"""Flow-matching sampling for FLUX.1: schedule with the resolution-dependent shift, latent packing,
the denoiser and Euler.

Model sampling: `x_sigma = (1 - sigma) * x0 + sigma * noise`, the transformer predicts the velocity
`v` and `x0 = x - sigma * v`. diffusers' FLUX transformer takes `timestep = sigma` and the raw
guidance value and multiplies both by 1000 itself.

Shift (dev): `sigma(t) = e^mu / (e^mu + (1/t - 1))` with `mu` linear in the number of image tokens,
0.5 at 256 tokens to 1.15 at 4096 (tokens = h * w / 16^2 in pixels); schnell uses no shift, as in the
reference implementation. The step grid is `t = linspace(1, 0, steps + 1)`. `denoise < 1` builds
`round(steps / denoise)` steps and keeps the last `steps` (img2img starts at the shifted sigma).

Latents are model-space (`(z - shift) * scale`), `[B, 16, H/8, W/8]`; the transformer sees them packed
2x2 into tokens of 64 with image ids `(0, row, col)` and text ids of zeros.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from leaxer_core.flux.text import FluxText
from leaxer_core.tools.parity.samplers import cpu_noise, sample_euler

BASE_TOKENS, MAX_TOKENS = 256, 4096
BASE_SHIFT, MAX_SHIFT = 0.5, 1.15
LATENT_CHANNELS = 16


def image_tokens(width: int, height: int) -> int:
    return (height // 16) * (width // 16)


def resolution_mu(width: int, height: int, base_shift: float = BASE_SHIFT, max_shift: float = MAX_SHIFT) -> float:
    """`mu` for an image size: linear in image tokens through (256, base_shift) and (4096, max_shift)."""
    slope = (max_shift - base_shift) / (MAX_TOKENS - BASE_TOKENS)
    return base_shift + slope * (image_tokens(width, height) - BASE_TOKENS)


def time_shift(mu: float, t: torch.Tensor) -> torch.Tensor:
    """`e^mu / (e^mu + (1/t - 1))`, with t = 0 mapped to 0."""
    t = t.double()
    shifted = math.exp(mu) / (math.exp(mu) + (1.0 / t.clamp_min(1e-12) - 1.0))
    return torch.where(t > 0, shifted, torch.zeros_like(t))


def flow_sigmas(steps: int, *, mu: float | None, denoise: float = 1.0) -> torch.Tensor:
    """`steps + 1` sigmas from (shifted) 1 down to 0; `mu=None` means no shift (schnell)."""
    if not 0.0 < denoise <= 1.0:
        raise ValueError("denoise must be in (0, 1]")
    total = steps if denoise >= 1.0 else int(round(steps / denoise))
    t = torch.linspace(1.0, 0.0, total + 1, dtype=torch.float64)
    sigmas = t if mu is None else time_shift(mu, t)
    return sigmas[-(steps + 1) :].float()


def pack(latents: torch.Tensor) -> torch.Tensor:
    """`[B, C, H, W]` -> `[B, H/2 * W/2, C * 4]` (2x2 patches, channel-major inside a patch)."""
    b, c, h, w = latents.shape
    x = latents.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(b, (h // 2) * (w // 2), c * 4)


def unpack(tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Inverse of `pack` for a latent of `height x width` (latent pixels)."""
    b, _, d = tokens.shape
    c = d // 4
    x = tokens.view(b, height // 2, width // 2, c, 2, 2).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(b, c, height, width)


def image_ids(height: int, width: int) -> torch.Tensor:
    """`[(H/2) * (W/2), 3]` ids `(0, row, col)` for a latent of `height x width`."""
    ids = torch.zeros(height // 2, width // 2, 3)
    ids[..., 1] = torch.arange(height // 2)[:, None]
    ids[..., 2] = torch.arange(width // 2)[None, :]
    return ids.reshape(-1, 3)


@dataclass
class FluxDenoiser:
    """`denoise(x, sigma) -> x0` for one prompt; `guidance=None` for schnell (no guidance embedder)."""

    transformer: torch.nn.Module
    text: FluxText
    guidance: float | None
    device: torch.device
    dtype: torch.dtype = torch.bfloat16
    step_times: list[float] = field(default_factory=list)

    def __post_init__(self):
        self._t5 = self.text.t5.to(self.device, self.dtype)
        self._pooled = self.text.pooled.to(self.device, self.dtype)
        self._txt_ids = torch.zeros(self._t5.shape[1], 3, device=self.device)

    @torch.inference_mode()
    def __call__(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        start = time.perf_counter()
        b, _, h, w = x.shape
        guidance = None if self.guidance is None else torch.full((b,), self.guidance, device=self.device)
        v = self.transformer(
            hidden_states=pack(x).to(self.dtype),
            encoder_hidden_states=self._t5.expand(b, -1, -1),
            pooled_projections=self._pooled.expand(b, -1),
            timestep=sigma.reshape(1).expand(b).to(self.device, self.dtype),
            img_ids=image_ids(h, w).to(self.device),
            txt_ids=self._txt_ids,
            guidance=guidance,
            return_dict=False,
        )[0]
        x0 = x - sigma * unpack(v.float(), h, w)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.step_times.append(time.perf_counter() - start)
        return x0


def sample_flux(
    denoiser: FluxDenoiser,
    *,
    width: int,
    height: int,
    steps: int,
    seed: int,
    mu: float | None,
    callback: Callable | None = None,
) -> torch.Tensor:
    """Text-to-image from pure noise (CPU generator): Euler over the flow schedule. Model-space latent on the CPU."""
    if width % 16 or height % 16:
        raise ValueError("FLUX image sizes must be multiples of 16")
    shape = (1, LATENT_CHANNELS, height // 8, width // 8)
    sigmas = flow_sigmas(steps, mu=mu).to(denoiser.device)
    x = cpu_noise(seed, shape).to(denoiser.device)  # sigma_0 = 1: the start is pure noise
    out = sample_euler(denoiser, x, sigmas, callback=callback)
    return out.float().cpu()
