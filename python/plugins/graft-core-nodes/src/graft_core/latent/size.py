"""Picture sizes of a family: the step its sides must be a multiple of, and the crop from the size that was sampled
back to the one that was asked for."""

from __future__ import annotations

import graft as g
import torch
from graft import In

from graft_core.family.registry import find_family

DOWNSCALE = 8  # the KL autoencoder's; other VAEs give theirs through the family's latent layout


def layout_of(arch: str):
    family = find_family(arch)
    return None if family is None else family.layout(arch)


def pixel_multiple(arch: str) -> int:
    """Image sides the VAE takes: the family's pixel multiple (its downscale, doubled for FLUX whose latents are packed
    2x2); an arch no family registered takes the KL downscale."""
    layout = layout_of(arch)
    return DOWNSCALE if layout is None else layout.pixel_multiple


def crop_input() -> In:
    """The `crop_to` input of a decoder. Graft fills it when a size was asked for that the family cannot sample."""
    return In("crop_to", "String", default="", advanced=True,
              description="WxH: crop the picture (centred) to this size. Leave it empty: a size the family cannot sample directly "
                          "is cropped back by itself.")


def crop_to(ctx: g.Context, pixels: torch.Tensor, size: str, arch: str) -> torch.Tensor:
    """Centre-crop `[N, C, H, W]` to `size` ("WxH"), scaled when the latent was resized after sampling (hires fix)."""
    if not size.strip():
        return pixels
    try:
        w, h = (int(n) for n in size.lower().replace("×", "x").split("x"))
    except ValueError:
        raise g.UserError(f"crop_to must be WxH, got {size!r}") from None
    height, width = pixels.shape[-2:]
    if (width, height) == (w, h):
        return pixels
    step = pixel_multiple(arch)
    tw, th = w, h
    if not (0 <= width - w < 2 * step and 0 <= height - h < 2 * step):  # more than rounded up: resized after sampling
        kx, ky = width / (-(-w // step) * step), height / (-(-h // step) * step)
        tw, th = round(w * kx), round(h * ky)
        if abs(kx - ky) > 0.02 or tw > width or th > height:
            ctx.log.info("crop_to %s does not fit the %dx%d picture: left as it is", size, width, height)
            return pixels
    top, left = (height - th) // 2, (width - tw) // 2
    return pixels[..., top:top + th, left:left + tw]
