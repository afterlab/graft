"""ImageCrop."""

from __future__ import annotations

import graft as lx
from graft import In, Out

from graft_core.image.tensors import rgb_of


@lx.node(
    id="ImageCrop",
    version="1.0",
    title="Crop image",
    category="image/transform",
    keywords=["ImageCrop", "crop image"],
    description="Cut a rectangle out of an image. The rectangle must start inside the image; a width or height "
                "that runs past the edge is trimmed to it.",
    inputs=[
        In("image", "Image"),
        In("x", "Int", default=0, min=0, max=16384),
        In("y", "Int", default=0, min=0, max=16384),
        In("width", "Int", default=512, min=1, max=16384, step=8),
        In("height", "Int", default=512, min=1, max=16384, step=8),
    ],
    outputs=[Out("image", "Image")],
    device="cpu",
    comfy=lx.comfy("ImageCrop", outputs=["image"], widgets=["width", "height", "x", "y"]),
)
def image_crop(ctx: lx.Context, *, image, x, y, width, height) -> dict:
    src = rgb_of(image)
    h, w = src.shape[1:3]
    if x < 0 or y < 0 or x >= w or y >= h:
        raise lx.UserError(f"the crop starts at ({x}, {y}), outside the {w}x{h} image")
    if width < 1 or height < 1:
        raise lx.UserError("the crop width and height must be at least 1")
    return {"image": lx.ImageValue(src[:, y : y + height, x : x + width].contiguous())}
