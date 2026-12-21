"""Resampling: Lanczos through Pillow per frame (exact, in float), the rest through torch on the device."""

from __future__ import annotations

import math

import graft as g
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from graft import In, Out

from graft_core.image.tensors import broadcast_batch, check_side, compute_device, mask_of, rgb_of

METHODS = ["lanczos", "bicubic", "bilinear", "area", "nearest"]
_TORCH_MODE = {"bicubic": "bicubic", "bilinear": "bilinear", "area": "area", "nearest": "nearest"}


def _lanczos(x: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """`[B, C, H, W]` resized plane by plane in 32-bit float (no 8-bit quantisation)."""
    planes = x.detach().float().cpu().numpy()
    out = np.empty((*planes.shape[:2], height, width), dtype=np.float32)
    for b in range(planes.shape[0]):
        for c in range(planes.shape[1]):
            img = Image.fromarray(planes[b, c], mode="F")
            out[b, c] = np.asarray(img.resize((width, height), Image.Resampling.LANCZOS), dtype=np.float32)
    return torch.from_numpy(out).clamp_(0.0, 1.0)


def resize_planes(x: torch.Tensor, width: int, height: int, method: str) -> torch.Tensor:
    """Resize `[B, C, H, W]` to `width` x `height` with one of METHODS; the result is clamped to 0..1."""
    if method not in METHODS:
        raise g.UserError(f"method must be one of {METHODS}, got {method!r}")
    check_side(width, height)
    if tuple(x.shape[-2:]) == (height, width):
        return x
    if method == "lanczos":
        return _lanczos(x, width, height).to(x.device)
    kwargs = {"antialias": True} if method in ("bicubic", "bilinear") else {}
    if method in ("bicubic", "bilinear"):
        kwargs["align_corners"] = False
    return F.interpolate(x.float(), size=(height, width), mode=_TORCH_MODE[method], **kwargs).clamp_(0.0, 1.0)


def cover_crop(x: torch.Tensor, width: int, height: int, mode: str = "bicubic", *, resize_same: bool = False) -> torch.Tensor:
    """`[B, C, H, W]` floats scaled to cover `width` x `height` (antialiased `bicubic` or `bilinear`) and centre-cropped to it.
    The result is not clamped: each node clamps or converts as it always did. A picture already at the covering size is not
    resized, unless `resize_same`: antialiasing at scale 1 returns the same numbers only for finite values, and LTX, video to
    video and Trim and fit have always run it. At most 16 pictures go through the resize at a time (memory; the numbers do not change)."""
    h, w = x.shape[-2:]
    s = max(width / w, height / h)
    nh, nw = max(height, round(h * s)), max(width, round(w * s))
    if resize_same or (nh, nw) != (h, w):
        size = {"size": (nh, nw), "mode": mode, "align_corners": False, "antialias": True}
        x = F.interpolate(x, **size) if x.shape[0] <= 16 else torch.cat([F.interpolate(c, **size) for c in x.split(16)])
    top, left = (nh - height) // 2, (nw - width) // 2
    return x[..., top : top + height, left : left + width]


def resize_image(image: torch.Tensor, width: int, height: int, method: str) -> torch.Tensor:
    """`[B, H, W, C]` -> `[B, height, width, C]`."""
    return resize_planes(image.permute(0, 3, 1, 2), width, height, method).permute(0, 2, 3, 1).contiguous()


def resize_mask(mask: torch.Tensor, width: int, height: int, method: str = "bilinear") -> torch.Tensor:
    """`[B, H, W]` -> `[B, height, width]`."""
    return resize_planes(mask.unsqueeze(1), width, height, method).squeeze(1)


MODES = ["to_size", "by_factor", "fit_inside", "fill_crop", "longest_side", "shortest_side", "megapixels"]
ROUNDINGS = ["nearest", "up", "down"]
PAD_MODES = ["color", "edge", "reflect"]


def round_to(n: float, multiple: int, rounding: str) -> int:
    """`n` rounded to a multiple of `multiple` (at least one multiple); `multiple` 1 rounds to an integer."""
    if rounding not in ROUNDINGS:
        raise g.UserError(f"round must be one of {ROUNDINGS}, got {rounding!r}")
    q = n / multiple
    q = math.ceil(q - 1e-9) if rounding == "up" else math.floor(q + 1e-9) if rounding == "down" else math.floor(q + 0.5)
    return max(1, q) * multiple


def fit_size(src_w: int, src_h: int, box_w: int, box_h: int) -> tuple[int, int]:
    """The largest size with the source's aspect ratio that fits inside the box (rounded, at least 1)."""
    s = min(box_w / src_w, box_h / src_h)
    return min(box_w, max(1, round(src_w * s))), min(box_h, max(1, round(src_h * s)))


def plan_size(src_w: int, src_h: int, mode: str, width: int, height: int, factor: float, size: int, megapixels: float,
              divisible_by: int = 1, rounding: str = "nearest", pad: bool = False) -> tuple[int, int, int, int]:
    """`(target_w, target_h, content_w, content_h)`: the output size and the size the picture itself takes in it.

    The content equals the target unless `pad` is on, when the picture keeps its aspect ratio and is centred in the target."""
    if not 1 <= divisible_by <= 128:
        raise g.UserError("divisible_by must be between 1 and 128")
    if mode not in MODES:
        raise g.UserError(f"mode must be one of {MODES}, got {mode!r}")
    if mode in ("to_size", "by_factor"):
        tw, th = target_size(src_w, src_h, mode, width, height, factor)
    elif mode in ("fit_inside", "fill_crop"):
        if width <= 0 or height <= 0:
            raise g.UserError(f"{mode} needs both a width and a height")
        tw, th = (width, height) if mode == "fill_crop" or pad else fit_size(src_w, src_h, width, height)
    elif mode == "megapixels":
        if megapixels <= 0:
            raise g.UserError("megapixels must be greater than 0")
        s = math.sqrt(megapixels * 1_000_000 / (src_w * src_h))
        tw, th = max(1, round(src_w * s)), max(1, round(src_h * s))
    else:
        if size <= 0:
            raise g.UserError("size must be greater than 0")
        s = size / (max(src_w, src_h) if mode == "longest_side" else min(src_w, src_h))
        tw, th = max(1, round(src_w * s)), max(1, round(src_h * s))
    if divisible_by > 1:
        tw, th = round_to(tw, divisible_by, rounding), round_to(th, divisible_by, rounding)
    check_side(tw, th)
    if pad and mode != "fill_crop":
        cw, ch = fit_size(src_w, src_h, tw, th)
    else:
        cw, ch = tw, th
    return tw, th, cw, ch


def pad_to(x: torch.Tensor, tw: int, th: int, how: str, color: tuple[float, float, float] | float) -> torch.Tensor:
    """Centre `[B, H, W, C]` in a `tw` x `th` canvas filled with a colour, the edge pixels or a mirror of the picture."""
    b, h, w, c = x.shape
    if (h, w) == (th, tw):
        return x
    if how not in PAD_MODES:
        raise g.UserError(f"pad_mode must be one of {PAD_MODES}, got {how!r}")
    x0, y0 = (tw - w) // 2, (th - h) // 2
    if how == "color":
        fill = torch.tensor([color] * c if isinstance(color, float) else color, dtype=x.dtype, device=x.device)
        out = fill.expand(b, th, tw, c).clone()
        out[:, y0 : y0 + h, x0 : x0 + w] = x
        return out
    pads = (x0, tw - w - x0, y0, th - h - y0)
    mode = "reflect" if how == "reflect" and max(pads[0], pads[1]) < w and max(pads[2], pads[3]) < h else "replicate"
    return F.pad(x.permute(0, 3, 1, 2), pads, mode=mode).permute(0, 2, 3, 1).contiguous()


def parse_color(text: str) -> tuple[float, float, float]:
    """`#RRGGBB` (or `#RGB`; a trailing alpha is ignored) as floats in 0..1."""
    t = text.strip().lstrip("#")
    if len(t) == 3:
        t = "".join(ch * 2 for ch in t)
    try:
        if len(t) not in (6, 8):
            raise ValueError(t)
        return tuple(int(t[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]
    except ValueError:
        raise g.UserError(f"pad_color must be a hex colour like #000000, got {text!r}") from None


def target_size(src_w: int, src_h: int, mode: str, width: int, height: int, factor: float) -> tuple[int, int]:
    """The output size of the to_size and by_factor modes; a zero side in `to_size` keeps the aspect ratio of the other."""
    if mode == "by_factor":
        if factor <= 0:
            raise g.UserError("factor must be greater than 0")
        w, h = max(1, round(src_w * factor)), max(1, round(src_h * factor))
    elif mode == "to_size":
        if width <= 0 and height <= 0:
            raise g.UserError("to_size needs a width or a height")
        w = width if width > 0 else max(1, round(src_w * height / src_h))
        h = height if height > 0 else max(1, round(src_h * width / src_w))
    else:
        raise g.UserError(f"mode must be to_size or by_factor, got {mode!r}")
    check_side(w, h)
    return w, h


def scale_to(image: torch.Tensor, w: int, h: int, method: str, crop: str) -> torch.Tensor:
    """Scale `[B, H, W, C]` to exactly `w` x `h`; `crop == "center"` covers the box and trims the overflow."""
    src_h, src_w = image.shape[1:3]
    if crop == "center":
        s = max(w / src_w, h / src_h)
        cw, ch = max(w, round(src_w * s)), max(h, round(src_h * s))
        out = resize_image(image, cw, ch, method)
        x0, y0 = (cw - w) // 2, (ch - h) // 2
        return out[:, y0 : y0 + h, x0 : x0 + w].contiguous()
    return resize_image(image, w, h, method)


@g.node(
    id="ImageScale",
    version="1.0",
    title="Scale image",
    category="image/transform",
    keywords=["ImageScale", "ImageScaleBy", "resize image", "scale image by", "Scale", "resize", "zoom", "letterbox",
              "pad", "fit", "megapixels", "longest side", "divisible by"],
    description="Resize an image. Modes: to_size (width x height; a zero side keeps the aspect ratio), by_factor, "
                "fit_inside (largest size inside the box, aspect kept), fill_crop (covers the box and trims the "
                "overflow), longest_side and shortest_side (to size pixels) and megapixels. divisible_by rounds the "
                "result to a multiple (nearest, up or down). pad keeps the aspect ratio and letterboxes the picture "
                "to the exact size with a colour, the edge pixels or a mirror; pad_mask is 1 over the padding and "
                "x, y, content_width and content_height give the picture's box. Lanczos is exact (Pillow, in float); "
                "the other methods run on the device. The optional mask follows the same transform (padding is 0); "
                "with no mask the mask output is all ones.",
    inputs=[
        In("image", "Image"),
        In("mask", "Mask", optional=True, description="Scaled with the image and returned as the mask output."),
        In("mode", "String", default="by_factor", choices=MODES),
        In("width", "Int", default=1024, min=0, max=16384, step=8, description="Target width (to_size, fit_inside, fill_crop)."),
        In("height", "Int", default=1024, min=0, max=16384, step=8, description="Target height (to_size, fit_inside, fill_crop)."),
        In("factor", "Float", default=2.0, min=0.05, max=16.0, step=0.05, description="For by_factor."),
        In("size", "Int", default=1024, min=1, max=16384, step=8, description="For longest_side and shortest_side."),
        In("megapixels", "Float", default=1.0, min=0.01, max=268.0, step=0.05, description="For megapixels."),
        In("method", "String", default="lanczos", choices=METHODS),
        In("crop", "String", default="none", choices=["none", "center"]),
        In("divisible_by", "Int", default=1, min=1, max=128, description="Round the output size to a multiple of this."),
        In("round", "String", default="nearest", choices=ROUNDINGS, description="How divisible_by rounds."),
        In("pad", "Bool", default=False, description="Letterbox the picture, aspect kept, to the exact output size."),
        In("pad_mode", "String", default="color", choices=PAD_MODES),
        In("pad_color", "String", default="#000000", widget=g.w.color(), description="Padding colour for pad_mode = color."),
    ],
    outputs=[
        Out("image", "Image"),
        Out("mask", "Mask"),
        Out("pad_mask", "Mask"),
        Out("x", "Int"),
        Out("y", "Int"),
        Out("content_width", "Int"),
        Out("content_height", "Int"),
    ],
    device="any",
    comfy=g.comfy("ImageScale", inputs={"upscale_method": "method"}, outputs=["image"], widgets=["method", "width", "height", "crop"]),
)
def image_scale(ctx: g.Context, *, image, mask=None, mode, width, height, factor, method, crop, size=1024, megapixels=1.0,
                divisible_by=1, round="nearest", pad=False, pad_mode="color", pad_color="#000000") -> dict:
    if crop not in ("none", "center"):
        raise g.UserError(f"crop must be none or center, got {crop!r}")
    src = rgb_of(image)
    sw, sh = src.shape[2], src.shape[1]
    tw, th, cw, ch = plan_size(sw, sh, mode, width, height, factor, size, megapixels, divisible_by, round, pad)
    if mode in ("by_factor", "fit_inside", "longest_side", "shortest_side", "megapixels"):
        crop = "none"
    elif mode == "fill_crop":
        crop = "center"
    device = compute_device(ctx) if method != "lanczos" else torch.device("cpu")
    out = scale_to(src.to(device), cw, ch, method, crop).cpu()
    x0, y0 = (tw - cw) // 2, (th - ch) // 2
    color = parse_color(pad_color)
    if (cw, ch) != (tw, th):
        out = pad_to(out, tw, th, pad_mode, color)
    pad_mask = torch.ones(out.shape[0], th, tw)
    pad_mask[:, y0 : y0 + ch, x0 : x0 + cw] = 0.0
    box = {"pad_mask": g.MaskValue(pad_mask), "x": x0, "y": y0, "content_width": cw, "content_height": ch}
    if mask is None:
        return {"image": g.ImageValue(out), "mask": g.MaskValue(torch.ones(out.shape[:3])), **box}
    m, _ = broadcast_batch(mask_of(mask), src[..., 0], "the mask and the image")
    if tuple(m.shape[1:]) != tuple(src.shape[1:3]):
        raise g.UserError(f"the mask is {m.shape[2]}x{m.shape[1]}, the image {src.shape[2]}x{src.shape[1]}; they must be the same size")
    m = scale_to(m.unsqueeze(-1).to(device), cw, ch, method, crop)[..., 0].cpu()
    if (cw, ch) != (tw, th):
        m = pad_to(m.unsqueeze(-1), tw, th, "color", 0.0)[..., 0]
    out, m = broadcast_batch(out, m, "the mask and the image")
    return {"image": g.ImageValue(out.contiguous()), "mask": g.MaskValue(m.contiguous()), **box}
