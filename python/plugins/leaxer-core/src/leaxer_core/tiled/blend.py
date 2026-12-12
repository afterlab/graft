"""Feathered pasting of a re-rendered tile over the running result."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from leaxer_core.tiled.grid import Rect


def gaussian_blur(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Separable Gaussian blur of `[H, W]` (sigma = radius / 2) with replicated edges, so a mask that reaches
    the border of the crop stays full there."""
    if radius <= 0:
        return mask
    sigma = radius / 2.0
    taps = torch.arange(-radius, radius + 1, dtype=torch.float32, device=mask.device)
    kernel = torch.exp(-(taps**2) / (2.0 * sigma * sigma))
    kernel /= kernel.sum()
    x = mask[None, None]
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), kernel.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), kernel.view(1, 1, -1, 1))
    return x[0, 0]


def paste_mask(crop: Rect, core: Rect, image_w: int, image_h: int, blur: int) -> torch.Tensor:
    """`[ch, cw]` weights: 1 over `core` (the part of the crop this pass owns), 0 over the context, feathered by
    `blur` pixels. Sides of the core that lie on the image border extend to the crop edge, and the blur never
    reaches further than the context the crop holds."""
    mask = torch.zeros(crop.h, crop.w)
    mask[core.y - crop.y : core.y1 - crop.y, core.x - crop.x : core.x1 - crop.x] = 1.0
    reach = min(
        [blur]
        + [m for m in (core.x - crop.x, crop.x1 - core.x1) if m > 0]
        + [m for m in (core.y - crop.y, crop.y1 - core.y1) if m > 0]
    )
    return gaussian_blur(mask, int(max(reach, 0)))


def reflect_to_multiple(x: torch.Tensor, multiple: int = 8) -> tuple[torch.Tensor, int, int]:
    """Pad `[B, C, H, W]` at the bottom and right to a multiple (reflecting where it can); returns the pad sizes."""
    h, w = x.shape[2:]
    ph, pw = (-h) % multiple, (-w) % multiple
    if not (ph or pw):
        return x, 0, 0
    mode = "reflect" if ph < h and pw < w else "replicate"
    return F.pad(x, (0, pw, 0, ph), mode=mode), ph, pw
