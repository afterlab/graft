"""MaskGrow and MaskFeather: morphological growing or shrinking and a Gaussian edge softening of masks."""

from __future__ import annotations

import graft as g
import torch
import torch.nn.functional as F
from graft import In, Out

from graft_core.image.tensors import compute_device, mask_of

MAX_PIXELS = 1024


def _cross(x: torch.Tensor) -> torch.Tensor:
    """Dilation by the 3x3 plus-shaped element (one pixel up, down, left, right)."""
    p = F.pad(x, (1, 1, 1, 1), mode="replicate")
    return torch.maximum(torch.maximum(p[..., 1:-1, 1:-1], torch.maximum(p[..., :-2, 1:-1], p[..., 2:, 1:-1])),
                         torch.maximum(p[..., 1:-1, :-2], p[..., 1:-1, 2:]))


def _square(x: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, stride=1)


def dilate(mask: torch.Tensor, pixels: int, tapered: bool) -> torch.Tensor:
    """`[B, H, W]` grown by `pixels`: a square footprint (hard corners), or with `tapered` an octagon made by alternating
    plus-shaped and square steps, which rounds the corners the way a disc would. The mask edge replicates, so
    a mask that touches the border keeps growing along it only inside the image."""
    if pixels <= 0:
        return mask
    if not tapered:
        k = 2 * pixels + 1
        return F.max_pool2d(F.pad(mask[:, None], (pixels,) * 4, mode="replicate"), k, stride=1)[:, 0]
    x = mask[:, None]
    for i in range(pixels):
        x = _cross(x) if i % 2 == 0 else _square(x)
    return x[:, 0]


def grow_mask(mask: torch.Tensor, pixels: int, tapered: bool) -> torch.Tensor:
    """Positive `pixels` grow, negative shrink (erosion is the dilation of the inverse)."""
    if pixels >= 0:
        return dilate(mask, pixels, tapered)
    return 1.0 - dilate(1.0 - mask, -pixels, tapered)


def feather_mask(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Separable Gaussian blur (sigma = radius / 2) of `[B, H, W]`; the border replicates."""
    if radius <= 0:
        return mask
    sigma = radius / 2.0
    taps = torch.arange(-radius, radius + 1, dtype=torch.float32, device=mask.device)
    kernel = torch.exp(-(taps**2) / (2.0 * sigma * sigma))
    kernel /= kernel.sum()
    x = mask[:, None]
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), kernel.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), kernel.view(1, 1, -1, 1))
    return x[:, 0].clamp(0.0, 1.0)


@g.node(
    id="MaskGrow",
    version="1.0",
    title="Grow mask",
    category="mask",
    keywords=["GrowMask", "expand mask", "dilate", "erode", "shrink mask"],
    description="Grow a mask by a number of pixels, or shrink it with a negative number. Tapered rounds the corners "
                "(an octagonal footprint); otherwise the footprint is a square.",
    inputs=[
        In("mask", "Mask"),
        In("pixels", "Int", default=8, min=-MAX_PIXELS, max=MAX_PIXELS),
        In("tapered", "Bool", default=True),
    ],
    outputs=[Out("mask", "Mask")],
    device="any",
    comfy=g.comfy("GrowMask", inputs={"expand": "pixels", "tapered_corners": "tapered"}, outputs=["mask"], widgets=["pixels", "tapered"]),
)
def mask_grow(ctx: g.Context, *, mask, pixels, tapered) -> dict:
    if abs(pixels) > MAX_PIXELS:
        raise g.UserError(f"pixels must be within +-{MAX_PIXELS}, got {pixels}")
    m = mask_of(mask).to(compute_device(ctx))
    return {"mask": g.MaskValue(grow_mask(m, pixels, tapered).cpu())}


@g.node(
    id="MaskFeather",
    version="1.0",
    title="Feather mask",
    category="mask",
    keywords=["FeatherMask", "blur mask", "soften mask"],
    description="Soften the edge of a mask with a Gaussian blur; the radius is in pixels (sigma = radius / 2).",
    inputs=[In("mask", "Mask"), In("radius", "Int", default=8, min=0, max=MAX_PIXELS, description="Width of the soft edge in pixels.")],
    outputs=[Out("mask", "Mask")],
    device="any",
    comfy=g.comfy("FeatherMask", inputs={}, outputs=["mask"], widgets=["radius"]),
)
def mask_feather(ctx: g.Context, *, mask, radius) -> dict:
    if not 0 <= radius <= MAX_PIXELS:
        raise g.UserError(f"radius must be within 0..{MAX_PIXELS}, got {radius}")
    m = mask_of(mask).to(compute_device(ctx))
    return {"mask": g.MaskValue(feather_mask(m, radius).cpu())}
