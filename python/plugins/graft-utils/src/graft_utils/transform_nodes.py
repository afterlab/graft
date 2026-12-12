"""Image transform nodes: Crop, Flip, Rotate, Scale, Transform and Translate.

Logic ported from the MIT-licensed isekai-comfy-node pack (see NOTICE). Frames go through Pillow in 8-bit RGB. Each node
takes an optional mask and applies the same geometry to it (float, no 8-bit rounding), so a mask stays aligned with its
image. The mask output is that transformed mask; with no mask input it is the coverage of the source image (1 where the
output shows source pixels, 0 on the black fill and outside the original area).
"""

from __future__ import annotations

from collections.abc import Callable

import graft as lx
import numpy as np
import torch
from graft import In, Out
from PIL import Image

from graft_core.image.tensors import broadcast_batch, check_side, mask_of, pil_to_tensor, rgb_of, to_pil
from graft_utils.common import slider

MASK_IN = In("mask", "Mask", optional=True, description="Transformed with the image and returned as the mask output.")
OUTS = [Out("image", "Image"), Out("mask", "Mask")]
RESAMPLE = {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC, "lanczos": Image.LANCZOS}


def apply_geometry(image, mask, geometry: Callable[[Image.Image], Image.Image]) -> dict:
    """Run `geometry` (a PIL image to PIL image function) on every frame and on its mask (mode F, black fill)."""
    imgs = rgb_of(image)
    if mask is None:
        masks = torch.ones(imgs.shape[:3])
    else:
        imgs, masks = broadcast_batch(imgs, mask_of(mask), "the mask and the image")
    out_i, out_m = [], []
    for frame, m in zip(imgs, masks):
        out_i.append(pil_to_tensor(geometry(to_pil(frame))))
        mp = Image.fromarray(m.detach().float().cpu().numpy(), "F")
        res = geometry(mp)
        out_m.append(torch.from_numpy(np.asarray(res, dtype=np.float32).copy()).clamp(0.0, 1.0))
    return {"image": lx.ImageValue(torch.stack(out_i)), "mask": lx.MaskValue(torch.stack(out_m))}


@lx.node(id="Crop", version="1.0", title="Crop",
         category="image/transform",
         keywords=["crop", "trim"],
         device="cpu", description="Cut a rectangle out of the image. The box is clamped to the image; from_center treats x and y as "
         "the centre of the box. A box with no pixels inside the image is an error.",
         inputs=[In("image", "Image"), MASK_IN, In("x", "Int", default=0, min=0, max=8192, step=1), In("y", "Int", default=0, min=0, max=8192, step=1),
                 In("width", "Int", default=512, min=1, max=8192, step=1), In("height", "Int", default=512, min=1, max=8192, step=1),
                 In("from_center", "Bool", default=False, label="from center")],
         outputs=OUTS)
def crop(ctx: lx.Context, *, image, mask, x, y, width, height, from_center) -> dict:
    left, top = (x - width // 2, y - height // 2) if from_center else (x, y)
    iw, ih = rgb_of(image).shape[2], rgb_of(image).shape[1]
    box = (max(0, min(left, iw)), max(0, min(top, ih)), max(0, min(left + width, iw)), max(0, min(top + height, ih)))
    if box[2] <= box[0] or box[3] <= box[1]:
        raise lx.UserError(f"the crop box {width}x{height} at ({left}, {top}) has no pixels inside the {iw}x{ih} image")
    return apply_geometry(image, mask, lambda im: im.crop(box))


@lx.node(id="Flip", version="1.0", title="Flip",
         category="image/transform",
         keywords=["ImageFlip", "mirror", "flip horizontal"],
         device="cpu", description="Mirror the image horizontally, vertically or both.",
         inputs=[In("image", "Image"), MASK_IN, In("direction", "String", default="horizontal", choices=["horizontal", "vertical", "both"])],
         outputs=OUTS)
def flip(ctx: lx.Context, *, image, mask, direction) -> dict:
    def geo(im: Image.Image) -> Image.Image:
        if direction in ("horizontal", "both"):
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        if direction in ("vertical", "both"):
            im = im.transpose(Image.FLIP_TOP_BOTTOM)
        return im
    return apply_geometry(image, mask, geo)


@lx.node(id="Rotate", version="1.0", title="Rotate",
         category="image/transform",
         keywords=["ImageRotate", "rotate image", "turn"],
         device="cpu", description="Rotate counter-clockwise by an angle in degrees around the centre. The corners "
         "are filled black; expand grows the canvas so nothing is cut off.",
         inputs=[In("image", "Image"), MASK_IN, In("angle", "Float", default=0.0, min=-360.0, max=360.0, step=0.1, widget=slider()),
                 In("expand", "Bool", default=False), In("resample", "String", default="bilinear", choices=["nearest", "bilinear", "bicubic"])],
         outputs=OUTS)
def rotate(ctx: lx.Context, *, image, mask, angle, expand, resample) -> dict:
    if angle == 0:
        return apply_geometry(image, mask, lambda im: im)
    return apply_geometry(image, mask, lambda im: im.rotate(angle, resample=RESAMPLE[resample], expand=bool(expand)))


@lx.node(id="Scale", version="1.0", title="Scale",
         category="image/transform",
         keywords=["ImageScale", "resize", "zoom"],
         device="cpu", description="Resize by a factor (scale_x, scale_y), by a percentage (scale_x and scale_y are "
         "percent) or to exact dimensions. Only the settings of the chosen method are used.",
         inputs=[In("image", "Image"), MASK_IN, In("scale_method", "String", default="factor", choices=["factor", "dimensions", "percentage"], label="scale method"),
                 In("scale_x", "Float", default=1.0, min=0.01, max=1000.0, step=0.01, label="scale x"),
                 In("scale_y", "Float", default=1.0, min=0.01, max=1000.0, step=0.01, label="scale y"),
                 In("width", "Int", default=512, min=1, max=8192, step=1), In("height", "Int", default=512, min=1, max=8192, step=1),
                 In("resampling", "String", default="lanczos", choices=list(RESAMPLE))],
         outputs=OUTS)
def scale(ctx: lx.Context, *, image, mask, scale_method, scale_x, scale_y, width, height, resampling) -> dict:
    ih, iw = rgb_of(image).shape[1:3]
    if scale_method == "factor":
        nw, nh = int(iw * scale_x), int(ih * scale_y)
    elif scale_method == "percentage":
        nw, nh = int(iw * scale_x / 100.0), int(ih * scale_y / 100.0)
    else:
        nw, nh = width, height
    nw, nh = max(1, nw), max(1, nh)
    check_side(nw, nh, "the scaled image")
    return apply_geometry(image, mask, lambda im: im if (nw, nh) == im.size else im.resize((nw, nh), RESAMPLE[resampling]))


def shifted(im: Image.Image, dx: int, dy: int) -> Image.Image:
    canvas = Image.new(im.mode, im.size, 0)
    canvas.paste(im, (dx, dy))
    return canvas


@lx.node(id="Transform", version="1.0", title="Transform",
         category="image/transform",
         keywords=["affine", "warp", "scale rotate translate"],
         device="cpu", description="Scale about the image size (Lanczos), rotate around the centre (bicubic, same canvas) "
         "and translate on a same-size black canvas, in that order.",
         inputs=[In("image", "Image"), MASK_IN, In("angle", "Float", default=0.0, min=-360.0, max=360.0, step=0.1, widget=slider()),
                 In("scale", "Float", default=1.0, min=0.01, max=10.0, step=0.01, widget=slider()),
                 In("translate_x", "Int", default=0, min=-8192, max=8192, step=1, label="translate x"),
                 In("translate_y", "Int", default=0, min=-8192, max=8192, step=1, label="translate y")],
         outputs=OUTS)
def transform(ctx: lx.Context, *, image, mask, angle, scale, translate_x, translate_y) -> dict:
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


@lx.node(id="Translate", version="1.0", title="Translate",
         category="image/transform",
         keywords=["move", "offset", "shift image", "pan"],
         device="cpu", description="Move the image by (x_offset, y_offset) pixels on a same-size black canvas; "
         "what moves off the edge is cut.",
         inputs=[In("image", "Image"), MASK_IN, In("x_offset", "Int", default=0, min=-8192, max=8192, step=1, label="x offset"),
                 In("y_offset", "Int", default=0, min=-8192, max=8192, step=1, label="y offset")],
         outputs=OUTS)
def translate(ctx: lx.Context, *, image, mask, x_offset, y_offset) -> dict:
    return apply_geometry(image, mask, lambda im: shifted(im, x_offset, y_offset) if (x_offset or y_offset) else im)
