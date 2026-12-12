"""Hint preparation: a control map in frame space meets the latent being sampled.

Hints are images `[B, H, W, 3]` float32 in 0..1 in *frame space* (the whole picture the user sees). The
sampler works on a latent of `h` x `w`, so the ControlNet needs the hint at `8h` x `8w` pixels:

- `crop` scales the hint to cover the target and trims the overflow evenly (aspect kept, nothing padded);
- `fit` scales it to fit inside and pads with black (zero hint = no structure there);
- `stretch` resizes to the target exactly.

When the latent is only part of a larger frame (a tile, a face crop: the sampler's `region`), the hint is
first cut to that rectangle, scaled from frame pixels to hint pixels, so a full-frame map lines up with
every crop. Masks go through the same steps as one-channel images. Resampling is bilinear with
antialiasing, in float (no 8-bit rounding).
"""

from __future__ import annotations

from typing import Any, Protocol

import leaxer as lx
import torch
import torch.nn.functional as F

RESIZE_MODES = ("crop", "fit", "stretch")


class RegionLike(Protocol):
    """The sampler's region (lane nodes' `Region`): where the latent sits in the frame, in pixels."""

    x: int
    y: int
    width: int
    height: int
    frame_width: int
    frame_height: int


def planes(image: torch.Tensor) -> torch.Tensor:
    """`[B, H, W, C]` (or `[B, H, W]` for a mask) -> `[B, C, H, W]` float32."""
    if image.ndim == 3:
        image = image.unsqueeze(-1)
    if image.ndim != 4:
        raise lx.UserError(f"a hint must be [batch, height, width, channels], got {tuple(image.shape)}")
    return image.permute(0, 3, 1, 2).float()


def resize(x: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """`[B, C, H, W]` to `width` x `height`, bilinear with antialiasing, clamped to 0..1."""
    if tuple(x.shape[-2:]) == (height, width):
        return x
    return F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False, antialias=True).clamp_(0.0, 1.0)


def fit(x: torch.Tensor, width: int, height: int, mode: str) -> torch.Tensor:
    """`[B, C, H, W]` to exactly `width` x `height` by one of RESIZE_MODES (module docstring)."""
    if mode not in RESIZE_MODES:
        raise lx.UserError(f"resize must be one of {list(RESIZE_MODES)}, got {mode!r}")
    src_h, src_w = x.shape[-2:]
    if mode == "stretch" or (src_w * height == src_h * width):
        return resize(x, width, height)
    if mode == "crop":
        s = max(width / src_w, height / src_h)
        cw, ch = max(width, round(src_w * s)), max(height, round(src_h * s))
        out = resize(x, cw, ch)
        x0, y0 = (cw - width) // 2, (ch - height) // 2
        return out[..., y0 : y0 + height, x0 : x0 + width]
    s = min(width / src_w, height / src_h)
    fw, fh = max(1, min(width, round(src_w * s))), max(1, min(height, round(src_h * s)))
    out = x.new_zeros((*x.shape[:2], height, width))
    x0, y0 = (width - fw) // 2, (height - fh) // 2
    out[..., y0 : y0 + fh, x0 : x0 + fw] = resize(x, fw, fh)
    return out


def crop_region(x: torch.Tensor, region: RegionLike | None) -> torch.Tensor:
    """The part of a frame-space `[B, C, H, W]` map under `region` (frame pixels scaled to map pixels)."""
    if region is None:
        return x
    src_h, src_w = x.shape[-2:]
    sx, sy = src_w / region.frame_width, src_h / region.frame_height
    x0, y0 = max(0, round(region.x * sx)), max(0, round(region.y * sy))
    x1 = min(src_w, max(x0 + 1, round((region.x + region.width) * sx)))
    y1 = min(src_h, max(y0 + 1, round((region.y + region.height) * sy)))
    return x[..., y0:y1, x0:x1]


def prepare(image: torch.Tensor, width: int, height: int, mode: str, region: RegionLike | None = None) -> torch.Tensor:
    """A frame-space hint `[B, H, W, 3]` (or mask `[B, H, W]`) as `[B, C, height, width]` for the network.
    When a region is given, `fit`/`crop` act on the region's own aspect, so a crop that matches the
    latent's aspect is a plain resize."""
    return fit(crop_region(planes(image), region), width, height, mode)


def batch_rows(x: torch.Tensor, b: int, what: str = "hint") -> torch.Tensor:
    """`[1 or b, ...]` -> `[b, ...]`: a single map repeats over the latent batch."""
    if x.shape[0] == b:
        return x
    if x.shape[0] == 1:
        return x.expand(b, *x.shape[1:])
    raise lx.UserError(f"the {what} has a batch of {x.shape[0]} but the latent has {b} (a batch of 1 repeats)")


def describe(region: Any) -> str:
    if region is None:
        return "whole frame"
    return f"region {region.width}x{region.height}+{region.x}+{region.y} of {region.frame_width}x{region.frame_height}"
