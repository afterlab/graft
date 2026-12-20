"""Image transform nodes: Flip, Rotate, Transform and Translate (crop and scale are graft.core's ImageCrop and ImageScale).

Logic ported from the MIT-licensed isekai-comfy-node pack (see NOTICE). Every colour plane goes through Pillow as a 32-bit
float image, so nothing is rounded to 8 bits. Each node takes an optional mask and applies the same geometry to it, so a
mask stays aligned with its image. The mask output is that transformed mask; with no mask input it is the coverage of the
source image (1 where the output shows source pixels, 0 on the black fill and outside the original area).
"""

from __future__ import annotations

from collections.abc import Callable

import graft as g
import numpy as np
import torch
from graft import In, Out
from PIL import Image

from graft_core.toolkit.images import broadcast_batch, check_side, mask_of, rgb_of
from graft_utils.common import slider

MASK_IN = In("mask", "Mask", optional=True, description="Transformed with the image and returned as the mask output.")
OUTS = [Out("image", "Image"), Out("mask", "Mask")]
RESAMPLE = {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC, "lanczos": Image.LANCZOS}


def plane(t: torch.Tensor, geometry: Callable[[Image.Image], Image.Image]) -> torch.Tensor:
    """One `[H, W]` float plane through `geometry` as a Pillow mode F image (black fill), clamped to 0..1."""
    res = geometry(Image.fromarray(t.detach().float().cpu().numpy(), "F"))
    return torch.from_numpy(np.asarray(res, dtype=np.float32).copy()).clamp_(0.0, 1.0)


def apply_geometry(image, mask, geometry: Callable[[Image.Image], Image.Image]) -> dict:
    """Run `geometry` (a PIL image to PIL image function) on every colour plane of every frame and on its mask."""
    imgs = rgb_of(image)
    if mask is None:
        masks = torch.ones(imgs.shape[:3])
    else:
        imgs, masks = broadcast_batch(imgs, mask_of(mask), "the mask and the image")
    out_i = [torch.stack([plane(frame[..., c], geometry) for c in range(3)], dim=-1) for frame in imgs]
    out_m = [plane(m, geometry) for m in masks]
    return {"image": g.ImageValue(torch.stack(out_i)), "mask": g.MaskValue(torch.stack(out_m))}


@g.node(id="Flip", version="1.0", title="Flip",
         category="image/transform",
         keywords=["ImageFlip", "mirror", "flip horizontal"],
         device="cpu", description="Mirror the image horizontally, vertically or both.",
         inputs=[In("image", "Image"), MASK_IN, In("direction", "String", default="horizontal", choices=["horizontal", "vertical", "both"])],
         outputs=OUTS)
def flip(ctx: g.Context, *, image, mask, direction) -> dict:
    def geo(im: Image.Image) -> Image.Image:
        if direction in ("horizontal", "both"):
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        if direction in ("vertical", "both"):
            im = im.transpose(Image.FLIP_TOP_BOTTOM)
        return im
    return apply_geometry(image, mask, geo)


@g.node(id="Rotate", version="1.0", title="Rotate",
         category="image/transform",
         keywords=["ImageRotate", "rotate image", "turn"],
         device="cpu", description="Rotate counter-clockwise by an angle in degrees around the centre. The corners "
         "are filled black; expand grows the canvas so nothing is cut off.",
         inputs=[In("image", "Image"), MASK_IN, In("angle", "Float", default=0.0, min=-360.0, max=360.0, step=0.1, widget=slider()),
                 In("expand", "Bool", default=False), In("resample", "String", default="bilinear", choices=["nearest", "bilinear", "bicubic"])],
         outputs=OUTS)
def rotate(ctx: g.Context, *, image, mask, angle, expand, resample) -> dict:
    if angle == 0:
        return apply_geometry(image, mask, lambda im: im)
    return apply_geometry(image, mask, lambda im: im.rotate(angle, resample=RESAMPLE[resample], expand=bool(expand)))


def shifted(im: Image.Image, dx: int, dy: int) -> Image.Image:
    canvas = Image.new(im.mode, im.size, 0)
    canvas.paste(im, (dx, dy))
    return canvas


@g.node(id="Transform", version="1.0", title="Transform",
         category="image/transform",
         keywords=["affine", "warp", "scale rotate translate"],
         device="cpu", description="Scale about the image size (Lanczos), rotate around the centre (bicubic, same canvas) "
         "and translate on a same-size black canvas, in that order.",
         inputs=[In("image", "Image"), MASK_IN, In("angle", "Float", default=0.0, min=-360.0, max=360.0, step=0.1, widget=slider()),
                 In("scale", "Float", default=1.0, min=0.01, max=10.0, step=0.01, widget=slider()),
                 In("translate_x", "Int", default=0, min=-8192, max=8192, step=1, label="translate x", description="Shift to the right in pixels."),
                 In("translate_y", "Int", default=0, min=-8192, max=8192, step=1, label="translate y", description="Shift down in pixels.")],
         outputs=OUTS)
def transform(ctx: g.Context, *, image, mask, angle, scale, translate_x, translate_y) -> dict:
    ih, iw = rgb_of(image).shape[1:3]
    nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
    check_side(nw, nh, "the scaled image")

    def geo(im: Image.Image) -> Image.Image:
        if scale != 1.0:
            im = im.resize((nw, nh), Image.LANCZOS)
        if angle != 0:
            im = im.rotate(angle, resample=Image.BICUBIC, expand=False)
        if translate_x or translate_y:
            im = shifted(im, translate_x, translate_y)
        return im
    return apply_geometry(image, mask, geo)


@g.node(id="Translate", version="1.0", title="Move image",
         category="image/transform",
         keywords=["move", "offset", "shift image", "pan"],
         device="cpu", description="Move the image by (x_offset, y_offset) pixels on a same-size black canvas; "
         "what moves off the edge is cut.",
         inputs=[In("image", "Image"), MASK_IN, In("x_offset", "Int", default=0, min=-8192, max=8192, step=1, label="x offset", description="Shift to the right in pixels."),
                 In("y_offset", "Int", default=0, min=-8192, max=8192, step=1, label="y offset", description="Shift down in pixels.")],
         outputs=OUTS)
def translate(ctx: g.Context, *, image, mask, x_offset, y_offset) -> dict:
    return apply_geometry(image, mask, lambda im: shifted(im, x_offset, y_offset) if (x_offset or y_offset) else im)
