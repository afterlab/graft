"""One sampler run for the sampling nodes: model sampling from the descriptor, sigmas, slicing, initial
noise, inpaint blending, previews and the sampler itself under the model manager.

- Initial noise is `ctx.noise(seed, shape)`: one CPU generator, the batch drawn in order, then moved to
  the device; a latent with `batch_index` draws item i alone (`start_index = i`), so items of a batch
  reproduce one by one.
- Advanced slicing: `start_step` / `end_step` cut the sigma sequence; without `return_leftover_noise`
  the last kept sigma is set to 0 (denoise to the end); `add_noise = false` starts from the latent as is.
- Inpaint (`noise_mask`, 1 = repaint): at every model call the input is m * x + (1 - m) * noised(original,
  sigma) and the x0 estimate m * x0 + (1 - m) * original; the result is blended once more at the last
  sigma, so the unmasked region is the original (or the original noised to sigma_end with leftover noise).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import leaxer as lx
import torch
import torch.nn.functional as F

from leaxer_core.loras.engine import use_model
from leaxer_core.sampling.guidance import Guided
from leaxer_core.sampling.model_sampling import ModelSampling, SamplingSpec
from leaxer_core.sampling.models import adapter_for
from leaxer_core.sampling.samplers import DISCARD_PENULTIMATE, SAMPLERS, NoiseSource
from leaxer_core.sampling.schedulers import SCHEDULERS, make_sigmas

LATENT_CHANNELS = {"discrete": 4, "flow": 16}


@dataclass
class Request:
    seed: int
    steps: int
    cfg: float
    sampler: str
    scheduler: str
    denoise: float = 1.0
    cfg_rescale: float = 0.0
    add_noise: bool = True
    start_step: int = 0
    end_step: int | None = None
    return_leftover_noise: bool = False


def noise_hash(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def initial_noise(ctx: lx.Context, seed: int, shape: tuple[int, ...], batch_index: list[int] | None) -> torch.Tensor:
    if not batch_index:
        return ctx.noise(seed, shape)
    return torch.cat([ctx.noise(seed, (1, *shape[1:]), start_index=int(i)) for i in batch_index])


def sliced_sigmas(ms: ModelSampling, req: Request) -> torch.Tensor:
    sigmas = make_sigmas(ms, req.scheduler, req.steps, req.denoise, discard_penultimate=req.sampler in DISCARD_PENULTIMATE)
    last = len(sigmas) - 1
    end = last if req.end_step is None else max(0, min(int(req.end_step), last))
    sigmas = sigmas[max(0, int(req.start_step)) : end + 1].clone()
    if end < last and not req.return_leftover_noise and len(sigmas):
        sigmas[-1] = 0.0
    return sigmas


class Inpaint:
    """Keeps the unmasked region on the original latent (module docstring)."""

    def __init__(self, inner: Guided, ms: ModelSampling, mask: torch.Tensor, original: torch.Tensor, noise: torch.Tensor):
        mask = mask.to(original.device, torch.float32)
        mask = mask.reshape(-1, 1, *mask.shape[-2:])
        if mask.shape[-2:] != original.shape[-2:]:
            mask = F.interpolate(mask, size=original.shape[-2:], mode="bilinear", align_corners=False)
        self.inner, self.ms, self.m, self.original, self.noise = inner, ms, mask.clamp(0, 1), original, noise

    def blend(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return x * self.m + self.ms.noised(self.original, self.noise, sigma) * (1.0 - self.m)

    def __call__(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return self.inner(self.blend(x, sigma), sigma) * self.m + self.original * (1.0 - self.m)


def _entries(cond: Any, side: str) -> list[Any] | None:
    if cond is None:
        return None
    if not cond.entries:
        raise lx.UserError(f"the {side} conditioning has no entries")
    return list(cond.entries)


def sample(ctx: lx.Context, *, model: lx.ModelHandle, positive: Any, negative: Any, latent: lx.LatentValue, req: Request) -> lx.LatentValue:
    if req.sampler not in SAMPLERS:
        raise lx.UserError(f"sampler must be one of {list(SAMPLERS)}, got {req.sampler!r}")
    if req.scheduler not in SCHEDULERS:
        raise lx.UserError(f"scheduler must be one of {list(SCHEDULERS)}, got {req.scheduler!r}")
    if req.denoise <= 0.0:
        return latent
    spec = SamplingSpec.of(model.descriptor, model.arch)
    samples = latent.samples
    b, c, h, w = samples.shape
    if c != LATENT_CHANNELS[spec.kind]:
        raise lx.UserError(f"a {model.arch} model samples {LATENT_CHANNELS[spec.kind]}-channel latents, this latent has {c}")
    ms = spec.build(width=w * 8, height=h * 8)
    sigmas = sliced_sigmas(ms, req)
    if len(sigmas) < 2:
        return latent
    device = ctx.device
    sigmas = sigmas.to(device)
    noise = initial_noise(ctx, req.seed, tuple(samples.shape), latent.batch_index).to(device, torch.float32)
    original = samples.to(device, torch.float32)
    full = req.add_noise and req.start_step <= 0 and req.denoise >= 1.0
    x = ms.start(original, noise, sigmas[0], full=full) if req.add_noise else original
    positive_entries = _entries(positive, "positive")
    negative_entries = _entries(negative, "negative")
    ctx.log.info("%s/%s on %s (%s): %d steps, sigma %.4g -> %.4g, cfg %g, noise %s", req.sampler, req.scheduler, model.arch,
                 spec.kind if spec.kind == "flow" else spec.prediction + (" ztsnr" if spec.ztsnr else ""), len(sigmas) - 1,
                 float(sigmas[0]), float(sigmas[-1]), req.cfg, noise_hash(noise))
    step = ctx.step_callback(len(sigmas) - 1, arch=model.arch)
    with use_model(ctx, model) as entry:
        network = adapter_for(spec.kind, entry.module, device, model.descriptor, guidance=spec.guidance)
        guided = Guided(network, ms, positive_entries, negative_entries, cfg=req.cfg, rescale=req.cfg_rescale)
        denoise = guided if latent.noise_mask is None else Inpaint(guided, ms, latent.noise_mask, original, noise)
        out = SAMPLERS[req.sampler](denoise, x, sigmas, noise=NoiseSource(req.seed, x, sigmas),
                                    callback=lambda i, _x, x0: step(i, x0), space=ms.space)
        if isinstance(denoise, Inpaint):
            out = denoise.blend(out, sigmas[-1])
    return lx.LatentValue(samples=out.float(), arch=latent.arch, noise_mask=latent.noise_mask, batch_index=latent.batch_index)
