"""ImageCrop."""

from __future__ import annotations

import graft as g
import torch
from graft import In, Out

from graft_core.image.tensors import broadcast_batch, mask_of, rgb_of


@g.node(
    id="ImageCrop",
    version="1.0",
    title="Crop image",
    category="image/transform",
    keywords=["ImageCrop", "crop image", "crop", "trim", "Crop"],
    description="Cut a rectangle out of an image, losslessly. A box that runs past the edge is trimmed to the image; "
                "from center treats x and y as the centre of the box. A box with no pixels inside the image is an error. "
                "The optional mask is cut with the image; with no mask the mask output is all ones.",
    inputs=[
        In("image", "Image"),
        In("mask", "Mask", optional=True, description="Cut with the image and returned as the mask output."),
        In("x", "Int", default=0, min=0, max=16384, widget=g.w.crop(image_port="image"),
           description="Left edge of the box (its centre with from center); the draw button beside it sets x, y, width "
                       "and height on the image."),
        In("y", "Int", default=0, min=0, max=16384, description="Top edge in pixels."),
        In("width", "Int", default=512, min=1, max=16384, step=8),
        In("height", "Int", default=512, min=1, max=16384, step=8),
        In("from_center", "Bool", default=False, label="from center"),
    ],
    outputs=[Out("image", "Image"), Out("mask", "Mask")],
    device="cpu",
    comfy=g.comfy("ImageCrop", outputs=["image"], widgets=["width", "height", "x", "y"]),
)
def image_crop(ctx: g.Context, *, image, mask=None, x, y, width, height, from_center=False) -> dict:
    src = rgb_of(image)
    masks = torch.ones(src.shape[:3]) if mask is None else mask_of(mask)
    src, masks = broadcast_batch(src, masks, "the mask and the image")
    h, w = src.shape[1:3]
    if width < 1 or height < 1:
        raise g.UserError("the crop width and height must be at least 1")
    left, top = (x - width // 2, y - height // 2) if from_center else (x, y)
    x0, y0, x1, y1 = max(0, min(left, w)), max(0, min(top, h)), max(0, min(left + width, w)), max(0, min(top + height, h))
    if x1 <= x0 or y1 <= y0:
        raise g.UserError(f"the crop box {width}x{height} at ({left}, {top}) has no pixels inside the {w}x{h} image")
    if tuple(masks.shape[1:]) != (h, w):
        raise g.UserError(f"the mask is {masks.shape[2]}x{masks.shape[1]}, the image {w}x{h}; they must be the same size")
    return {"image": g.ImageValue(src[:, y0:y1, x0:x1].contiguous()), "mask": g.MaskValue(masks[:, y0:y1, x0:x1].contiguous())}
