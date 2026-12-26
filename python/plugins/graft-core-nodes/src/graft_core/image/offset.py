"""ImageOffset."""

from __future__ import annotations

import graft as g
import torch
from graft import In, Out

from graft_core.image.tensors import rgb_of


@g.node(
    id="ImageOffset",
    version="1.0",
    title="Offset image",
    category="image/transform",
    keywords=["ImageOffset", "offset", "roll", "shift", "wrap", "seam", "tileable", "seamless", "make tileable check"],
    description="Move a picture sideways and down; what leaves at one edge comes back at the other. At 50 % the edges meet in the middle, "
                "where a seam of a texture that should tile is easy to see.",
    inputs=[
        In("image", "Image"),
        In("x", "Float", default=50.0, min=-100.0, max=100.0, step=1.0, label="Right (%)", description="Per cent of the width; below 0 moves left."),
        In("y", "Float", default=50.0, min=-100.0, max=100.0, step=1.0, label="Down (%)", description="Per cent of the height; below 0 moves up."),
    ],
    outputs=[Out("image", "Image")],
    device="cpu",
)
def image_offset(ctx: g.Context, *, image, x: float, y: float) -> dict:
    src = rgb_of(image)
    h, w = src.shape[1:3]
    return {"image": g.ImageValue(torch.roll(src, (round(h * y / 100.0), round(w * x / 100.0)), dims=(1, 2)).contiguous())}
