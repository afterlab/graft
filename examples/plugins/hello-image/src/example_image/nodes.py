"""Vignette: the smallest useful image node. Declarations only record; the body runs in the worker."""

from __future__ import annotations

import graft as lx
from graft import In, Out


def parse_hex(color: str) -> tuple[float, float, float]:
    """`#rrggbb` -> floats in 0..1; anything else is the user's mistake, so a UserError."""
    text = color.strip().lstrip("#")
    if len(text) != 6 or any(c not in "0123456789abcdefABCDEF" for c in text):
        raise lx.UserError(f"color must look like #rrggbb, got {color!r}")
    return tuple(int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


@lx.node(
    id="Vignette",
    version="1.0",
    title="Vignette",
    category="examples/image",
    description="Darken (or tint) the corners of an image. Works on every item of a batch.",
    inputs=[
        In("image", "Image"),
        In("strength", "Float", default=0.6, min=0.0, max=1.0, step=0.05, widget=lx.w.slider()),
        In("radius", "Float", default=0.75, min=0.1, max=2.0, step=0.05,
           description="Where the falloff starts, as a fraction of the half diagonal."),
        In("color", "String", default="#000000", widget=lx.w.color(), description="The colour the corners fade to."),
    ],
    outputs=[Out("image", "Image")],
    device="any",
)
def vignette(ctx: lx.Context, *, image: lx.ImageValue, strength: float, radius: float, color: str) -> dict:
    import torch

    rgb = parse_hex(color)
    x = image.tensor  # [B, H, W, C] float32 0..1, on whatever device the previous node left it
    b, h, w, c = x.shape
    ys = torch.linspace(-1.0, 1.0, h, device=x.device).view(h, 1)
    xs = torch.linspace(-1.0, 1.0, w, device=x.device).view(1, w)
    dist = torch.sqrt(xs * xs + ys * ys) / (2 ** 0.5)  # 0 in the centre, 1 in the corners
    falloff = ((dist - radius) / max(1e-6, 1.0 - radius)).clamp(0.0, 1.0) if radius < 1.0 else torch.zeros_like(dist)
    weight = (falloff * strength).view(1, h, w, 1)
    tint = torch.tensor(rgb[:3] + (1.0,) * (c - 3), device=x.device, dtype=x.dtype)[:c].view(1, 1, 1, c)
    ctx.log.info("vignette %dx%d x%d: strength %.2f, radius %.2f, colour %s", w, h, b, strength, radius, color)
    return {"image": lx.ImageValue(x * (1 - weight) + tint * weight)}
