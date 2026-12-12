"""One loaded SDXL checkpoint with the gate's encode -> sample -> decode path."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from leaxer_core.loading.sdxl import load_sdxl_checkpoint
from leaxer_core.loading.vae import decode
from leaxer_core.sampling.samplers import run_sampler
from leaxer_core.tools.parity.denoise import SdxlDenoiser, size_ids
from leaxer_core.tools.parity.images import tensor_hash, to_pil
from leaxer_core.sampling.model_sampling import DiscreteSchedule
from leaxer_core.sampling.schedulers import make_sigmas
from leaxer_core.conditioning.sdxl_text import SdxlText, encode_sdxl


@dataclass
class Render:
    latent: torch.Tensor  # model-space latent on the CPU, float32
    image: Image.Image
    latent_hash: str
    seconds: float
    model_calls: int


class SdxlRig:
    def __init__(self, path: str | Path, *, device: str = "cuda", prediction: str = "auto"):
        start = time.perf_counter()
        self.ckpt = load_sdxl_checkpoint(path, device=device, prediction=prediction)
        torch.cuda.synchronize()
        self.load_seconds = time.perf_counter() - start
        self.device = torch.device(device)
        self.schedule = DiscreteSchedule(ztsnr=self.ckpt.prediction.ztsnr)

    @property
    def models(self) -> dict[str, torch.nn.Module]:
        return {"unet": self.ckpt.unet, "clip_l": self.ckpt.clip_l, "clip_g": self.ckpt.clip_g}

    def encode(self, text: str, *, last_layer: int = -2, weighting: str = "comfy") -> SdxlText:
        return encode_sdxl(self.ckpt.clip_l, self.ckpt.clip_g, text, last_layer=last_layer, weighting=weighting)

    def sample(
        self,
        positive: SdxlText,
        negative: SdxlText | None,
        *,
        sampler: str,
        scheduler: str,
        steps: int,
        cfg: float,
        seed: int,
        width: int,
        height: int,
    ) -> tuple[torch.Tensor, int]:
        denoiser = SdxlDenoiser(
            self.ckpt.unet, self.schedule, self.ckpt.prediction, positive, negative, cfg, size_ids(height, width)
        )
        sigmas = make_sigmas(self.schedule, scheduler, steps)
        shape = (1, 4, height // 8, width // 8)
        latent = run_sampler(sampler, denoiser, sigmas, seed=seed, shape=shape, device=self.device)
        return latent.float().cpu(), denoiser.calls

    def decode(self, latent: torch.Tensor, vae=None) -> Image.Image:
        return to_pil(decode(vae or self.ckpt.vae, latent)[0])

    def render(self, positive: SdxlText, negative: SdxlText | None, **kw) -> Render:
        torch.cuda.synchronize()
        start = time.perf_counter()
        latent, calls = self.sample(positive, negative, **kw)
        image = self.decode(latent)
        torch.cuda.synchronize()
        return Render(latent, image, tensor_hash(latent), time.perf_counter() - start, calls)

    def close(self) -> None:
        del self.ckpt
        torch.cuda.empty_cache()
