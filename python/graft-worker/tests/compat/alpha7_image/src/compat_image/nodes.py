"""An image loader in the shape of an outside plugin: a file input with an extension list, two select inputs, an image and a mask."""

from __future__ import annotations

import graft as g
import torch
from graft import In, Out


@g.node(
    id="LoadSample",
    version="2.0",
    title="Load sample image",
    category="image/io",
    keywords=["sample", "compat"],
    description="Reads a picture and gives it with a mask: from its alpha, or the whole picture selected.",
    inputs=[
        In("file", "File<image/x-sample>", extensions=[".smp", ".sample"], widget=g.w.image(), description="The picture to read."),
        In("icc", "String", default="convert to sRGB", choices=["convert to sRGB", "ignore"], widget=g.w.select(), advanced=True),
        In("mask_from", "String", default="alpha", choices=["alpha", "selection"], widget=g.w.select(), advanced=True),
    ],
    outputs=[Out("image", "Image"), Out("mask", "Mask")],
    device="cpu",
)
def load_sample(ctx: g.Context, *, file, icc, mask_from) -> dict:
    image = torch.zeros(1, 4, 4, 3)
    return {"image": g.ImageValue(image), "mask": g.MaskValue(torch.zeros(1, 4, 4))}
