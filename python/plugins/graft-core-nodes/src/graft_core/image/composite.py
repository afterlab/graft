"""ImageComposite: paste a source image onto a destination with a blend mode, an opacity and an optional mask."""

from __future__ import annotations

from typing import Callable

import graft as g
import torch
from graft import In, Out

from graft_core.image.scale import resize_mask
from graft_core.image.tensors import broadcast_batch, mask_of, rgb_of


def _overlay(b: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return torch.where(b <= 0.5, 2.0 * b * s, 1.0 - 2.0 * (1.0 - b) * (1.0 - s))


def _soft_light(b: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """The W3C compositing formula."""
    d = torch.where(b <= 0.25, ((16.0 * b - 12.0) * b + 4.0) * b, b.sqrt())
    return torch.where(s <= 0.5, b - (1.0 - 2.0 * s) * b * (1.0 - b), b + (2.0 * s - 1.0) * (d - b))


BLENDS: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "normal": lambda b, s: s,
    "multiply": lambda b, s: b * s,
    "screen": lambda b, s: 1.0 - (1.0 - b) * (1.0 - s),
    "overlay": _overlay,
    "soft_light": _soft_light,
    "add": lambda b, s: (b + s).clamp(0.0, 1.0),
    "subtract": lambda b, s: (b - s).clamp(0.0, 1.0),
    "difference": lambda b, s: (b - s).abs(),
    "lighten": torch.maximum,
    "darken": torch.minimum,
}


def composite(dst: torch.Tensor, src: torch.Tensor, x: int, y: int, *, blend: str = "normal", opacity: float = 1.0,
              mask: torch.Tensor | None = None) -> torch.Tensor:
    """`dst` `[B, H, W, 3]` with `src` `[B, h, w, 3]` placed with its top-left corner at (x, y), which may lie
    partly or fully outside; `mask` `[B, h, w]` (source size) scales the opacity per pixel."""
    if blend not in BLENDS:
        raise g.UserError(f"blend must be one of {list(BLENDS)}, got {blend!r}")
    dst, src = broadcast_batch(dst, src, "ImageComposite")
    h, w = dst.shape[1:3]
    sh, sw = src.shape[1:3]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + sw, w), min(y + sh, h)
    out = dst.clone()
    if x1 <= x0 or y1 <= y0:
        return out
    s = src[:, y0 - y : y1 - y, x0 - x : x1 - x]
    base = dst[:, y0:y1, x0:x1]
    alpha = torch.full(s.shape[:3], float(opacity), device=dst.device)
    if mask is not None:
        m = mask.to(dst.device)
        if tuple(m.shape[1:]) != (sh, sw):
            m = resize_mask(m, sw, sh)
        m, _ = broadcast_batch(m, src[..., 0], "ImageComposite mask")
        alpha = alpha * m[:, y0 - y : y1 - y, x0 - x : x1 - x].clamp(0.0, 1.0)
    mixed = BLENDS[blend](base, s)
    out[:, y0:y1, x0:x1] = base + (mixed - base) * alpha.unsqueeze(-1)
    return out


@g.node(
    id="ImageComposite",
    version="1.0",
    title="Paste image",
    category="image/blend",
    keywords=["ImageCompositeMasked", "composite images", "composite", "overlay", "composite masked"],
    description="Paste a source image onto a destination at (x, y) with a blend mode, an opacity and an optional mask "
                "(the mask has the source's size; other sizes are resampled). The source may reach past the edges. "
                "To mix two whole images, use Blend images.",
    inputs=[
        In("destination", "Image"),
        In("source", "Image"),
        In("x", "Int", default=0, min=-16384, max=16384, description="Pixels from the left edge (below 0: partly outside)."),
        In("y", "Int", default=0, min=-16384, max=16384, description="Pixels from the top edge (below 0: partly outside)."),
        In("mask", "Mask", optional=True),
        In("blend", "String", default="normal", choices=list(BLENDS)),
        In("opacity", "Float", default=1.0, min=0.0, max=1.0, step=0.01, widget=g.w.slider(), description="0 (invisible) to 1 (opaque)."),
    ],
    outputs=[Out("image", "Image")],
    device="cpu",
    comfy=g.comfy("ImageCompositeMasked", inputs={"destination": "destination", "source": "source"}, outputs=["image"],
                   widgets=["x", "y"]),
)
def image_composite(ctx: g.Context, *, destination, source, x, y, mask, blend, opacity) -> dict:
    out = composite(rgb_of(destination, "destination"), rgb_of(source, "source"), x, y, blend=blend, opacity=opacity,
                    mask=None if mask is None else mask_of(mask))
    return {"image": g.ImageValue(out)}
