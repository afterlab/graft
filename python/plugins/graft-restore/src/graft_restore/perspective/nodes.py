"""PerspectiveCorrect and Keystone: rectify a tilted quadrilateral with a torch homography."""

from __future__ import annotations

import math

import graft as g
import torch
from graft import In, Out

from graft_restore.perspective import homography as hg

CATEGORY = "restore/perspective"
MAX_SIDE = 16384


def _images(value) -> torch.Tensor:
    t = value.tensor if isinstance(value, g.ImageValue) else value
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if t.ndim != 4 or t.shape[-1] < 3:
        raise g.UserError(f"image must have shape [batch, height, width, 3], got {tuple(t.shape)}")
    return t[..., :3].float()


def _rectify(ctx: g.Context, img: torch.Tensor, quad: list[tuple[float, float]], out_w: int, out_h: int, method: str) -> dict:
    """Map the source quadrilateral `quad` (pixels; top-left, top-right, bottom-right, bottom-left) to the full out_w x out_h frame."""
    if not hg.is_convex(quad):
        raise g.UserError("the four corners must form a convex quadrilateral in the order top-left, top-right, bottom-right, bottom-left")
    if not (1 <= out_w <= MAX_SIDE and 1 <= out_h <= MAX_SIDE):
        raise g.UserError(f"the result would be {out_w}x{out_h}; each side must be between 1 and {MAX_SIDE}")
    rect = torch.tensor([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], dtype=torch.float64)
    h = hg.solve_homography(rect, torch.tensor(quad, dtype=torch.float64))  # output pixel -> source pixel
    dev = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    out, valid = hg.warp(img.to(dev), h, out_w, out_h, mode=method)
    return {"image": g.ImageValue(out.cpu()), "mask": g.MaskValue(valid.cpu())}


@g.node(
    id="PerspectiveCorrect",
    version="1.0",
    title="Perspective correct",
    category=CATEGORY,
    keywords=["perspective", "homography", "four point", "rectify", "flatten", "document", "deskew", "warp"],
    description="Flatten a tilted rectangle (a document, a screen, a building face) to a straight-on view. Give its four corners as "
                "fractions of the image (0,0 is the top-left of the picture, 1,1 the bottom-right), clockwise from the top-left corner. "
                "The result is the rectangle only. With `auto` size the width is the longer of the top and bottom edges and the height "
                "follows from the true shape of the rectangle, which the four corners reveal when the picture was taken by an ordinary "
                "camera (a page photographed at an angle comes out with the page's own proportions); where they do not, the longer "
                "of the left and right edges. custom takes width and height. The mask is 1 where the source existed (corners outside the picture leave 0).",
    inputs=[
        In("image", "Image"),
        In("tl_x", "Float", label="Top-left X", default=0.1, min=-1.0, max=2.0, step=0.001),
        In("tl_y", "Float", label="Top-left Y", default=0.1, min=-1.0, max=2.0, step=0.001),
        In("tr_x", "Float", label="Top-right X", default=0.9, min=-1.0, max=2.0, step=0.001),
        In("tr_y", "Float", label="Top-right Y", default=0.1, min=-1.0, max=2.0, step=0.001),
        In("br_x", "Float", label="Bottom-right X", default=0.9, min=-1.0, max=2.0, step=0.001),
        In("br_y", "Float", label="Bottom-right Y", default=0.9, min=-1.0, max=2.0, step=0.001),
        In("bl_x", "Float", label="Bottom-left X", default=0.1, min=-1.0, max=2.0, step=0.001),
        In("bl_y", "Float", label="Bottom-left Y", default=0.9, min=-1.0, max=2.0, step=0.001),
        In("size", "String", default="auto", choices=["auto", "custom"]),
        In("width", "Int", default=1024, min=1, max=MAX_SIDE, step=1, description="Used when size is custom."),
        In("height", "Int", default=1024, min=1, max=MAX_SIDE, step=1, description="Used when size is custom."),
        In("method", "String", default="bicubic", choices=["bicubic", "bilinear"], advanced=True),
    ],
    outputs=[Out("image", "Image"), Out("mask", "Mask")],
    device="cpu",
)
def perspective_correct(ctx: g.Context, *, image, tl_x, tl_y, tr_x, tr_y, br_x, br_y, bl_x, bl_y, size, width, height, method) -> dict:
    img = _images(image)
    _, h, w, _ = img.shape
    quad = [(tl_x * w, tl_y * h), (tr_x * w, tr_y * h), (br_x * w, br_y * h), (bl_x * w, bl_y * h)]
    if size == "auto":
        top, bottom = math.dist(quad[0], quad[1]), math.dist(quad[3], quad[2])
        left, right = math.dist(quad[0], quad[3]), math.dist(quad[1], quad[2])
        out_w, out_h = max(1, round(max(top, bottom))), max(1, round(max(left, right)))
        # The edges alone cannot tell a page seen at an angle from a wide one; the corners can (camera with square pixels, centred).
        aspect = hg.aspect_ratio(quad, w, h)
        if aspect is not None and (out_w / out_h) / 3.0 <= aspect <= (out_w / out_h) * 3.0:
            out_h = max(1, round(out_w / aspect))
            ctx.log.info("the corners say the rectangle is %.3f times as wide as high; result %dx%d", aspect, out_w, out_h)
    else:
        out_w, out_h = int(width), int(height)
    return _rectify(ctx, img, quad, out_w, out_h, method)


@g.node(
    id="Keystone",
    version="1.0",
    title="Keystone",
    category=CATEGORY,
    keywords=["keystone", "vertical perspective", "converging verticals", "architecture", "tilt shift correction"],
    description="Straighten converging lines in a photo. `vertical` above 0 stretches the top (a building shot looking up, whose top "
                "leans in); below 0 stretches the bottom. `horizontal` above 0 stretches the right edge likewise; below 0 "
                "the left edge. The size is kept; the picture is cropped in by the amount corrected.",
    inputs=[
        In("image", "Image"),
        In("vertical", "Float", default=0.0, min=-0.8, max=0.8, step=0.01, widget=g.w.slider(), description="Fraction of the width the top (or bottom) edge is stretched by, per side x 2."),
        In("horizontal", "Float", default=0.0, min=-0.8, max=0.8, step=0.01, widget=g.w.slider(), description="The same for left and right."),
        In("method", "String", default="bicubic", choices=["bicubic", "bilinear"], advanced=True),
    ],
    outputs=[Out("image", "Image"), Out("mask", "Mask")],
    device="cpu",
)
def keystone(ctx: g.Context, *, image, vertical, horizontal, method) -> dict:
    img = _images(image)
    _, h, w, _ = img.shape
    v, k = float(vertical) * 0.25 * w, float(horizontal) * 0.25 * h  # inset of the narrower edge, per side
    tl, tr, br, bl = [0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]
    if v > 0:
        tl[0] += v; tr[0] -= v
    else:
        bl[0] -= v; br[0] += v
    if k > 0:
        tr[1] += k; br[1] -= k
    else:
        tl[1] -= k; bl[1] += k
    return _rectify(ctx, img, [tuple(tl), tuple(tr), tuple(br), tuple(bl)], w, h, method)
