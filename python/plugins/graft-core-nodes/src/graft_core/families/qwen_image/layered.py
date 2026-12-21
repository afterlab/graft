"""Qwen-Image-Layered (diffusers `QwenImageLayeredPipeline`, Apache-2.0): the input picture at the 640 or 1024
bucket's area, its RGBA-VAE latent as the condition frame, `layers + 1` target frames (frame 0 is the recomposed
picture, frames 1.. the RGBA layers, top layer first as the release orders them), and the release's linear time shift.

The shift is a sampler hook (`qwen_image.layered_shift`, on every Layered model's descriptor): mu =
sqrt(condition tokens / 256) from the latent's frame size (2.5 at 640x640, 4 at 1024x1024), sigma = mu t / (1 + (mu - 1) t),
no terminal (the release's scheduler_config: time_shift_type linear, shift_terminal false). It applies to the unshifted
schedule of the descriptor's `none` shift only, so a Set flow shift node replaces it.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from graft_core.families.qwen_image import config as C
from graft_core.sampling import extensions

HOOK = "qwen_image.layered_shift"


def mu_for(height: int, width: int) -> float:
    """The release's mu for a latent frame of `height x width` cells: sqrt((h/2)(w/2) / 256)."""
    return math.sqrt((height // C.PATCH) * (width // C.PATCH) / C.LAYERED_BASE_TOKENS)


def linear_shift(sigmas: torch.Tensor, mu: float) -> torch.Tensor:
    """diffusers `_time_shift_linear` with sigma 1: mu / (mu + 1/t - 1) = mu t / (1 + (mu - 1) t); 0 stays 0."""
    t = sigmas.double()
    return (mu * t / (1.0 + (mu - 1.0) * t)).to(sigmas.dtype)


class LayeredShift:
    def __init__(self, mu: float):
        self.mu = mu

    def sigmas(self, sigmas: torch.Tensor, ms: Any) -> torch.Tensor:
        unshifted = getattr(ms, "mu", None) is None and getattr(ms, "sigma_shift", None) is None and \
            getattr(ms, "logit_normal", None) is None and getattr(ms, "saved", None) is None
        return linear_shift(sigmas, self.mu) if unshifted else sigmas


def _factory(info: Any, params: dict) -> LayeredShift | None:
    shape = tuple(info.latent_shape)
    if len(shape) < 4:
        return None
    return LayeredShift(mu_for(int(shape[-2]), int(shape[-1])))


extensions.register_hook(HOOK, _factory, title="Qwen-Image Layered's schedule")


def bucket_size(width: int, height: int, resolution: int) -> tuple[int, int]:
    """(width, height) of the release's bucket: the picture's aspect at about `resolution`^2 pixels, sides rounded to 32
    (`calculate_dimensions`), then floored to the 16-pixel multiple."""
    from graft_core.text.vision.resize import area_size

    w, h = area_size(width, height, target=resolution * resolution, multiple=C.AREA_MULTIPLE)
    return w // C.PIXEL_MULTIPLE * C.PIXEL_MULTIPLE, h // C.PIXEL_MULTIPLE * C.PIXEL_MULTIPLE


def rgba_picture(image: torch.Tensor, alpha: torch.Tensor | None) -> torch.Tensor:
    """One `[H, W, 4]` RGBA picture from a Graft image item `[H, W, 3]` (or 4) and an optional alpha `[H, W]` (opaque without)."""
    import torch.nn.functional as F

    rgb = image[..., :3].float()
    if alpha is None:
        a = image[..., 3].float() if image.shape[-1] == 4 else torch.ones(rgb.shape[:2])
    else:
        a = alpha.float()
        if tuple(a.shape) != tuple(rgb.shape[:2]):
            a = F.interpolate(a[None, None], size=rgb.shape[:2], mode="bilinear", align_corners=False)[0, 0]
    return torch.cat([rgb, a.clamp(0, 1)[..., None]], dim=-1)


# Stays: a stretch through Pillow in 8 bits (diffusers' image processor); `cover_crop` keeps the aspect and works on floats.
def resized(picture: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """An `[H, W, 4]` picture resized to `width x height` with Lanczos (PIL, as diffusers' image processor), 0..1."""
    import numpy as np

    from graft_core.text.vision.resize import stretch

    pic = stretch(picture, width, height)
    return torch.from_numpy(np.asarray(pic.convert("RGBA"), dtype=np.float32) / 255.0)
