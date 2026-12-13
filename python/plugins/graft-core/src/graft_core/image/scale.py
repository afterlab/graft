"""Resampling: Lanczos through Pillow per frame (exact, in float), the rest through torch on the device."""

from __future__ import annotations

import graft as lx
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
        raise lx.UserError(f"method must be one of {METHODS}, got {method!r}")
    check_side(width, height)
    if tuple(x.shape[-2:]) == (height, width):
        return x
    if method == "lanczos":
        return _lanczos(x, width, height).to(x.device)
    kwargs = {"antialias": True} if method in ("bicubic", "bilinear") else {}
    if method in ("bicubic", "bilinear"):
        kwargs["align_corners"] = False
    return F.interpolate(x.float(), size=(height, width), mode=_TORCH_MODE[method], **kwargs).clamp_(0.0, 1.0)


def resize_image(image: torch.Tensor, width: int, height: int, method: str) -> torch.Tensor:
    """`[B, H, W, C]` -> `[B, height, width, C]`."""
    return resize_planes(image.permute(0, 3, 1, 2), width, height, method).permute(0, 2, 3, 1).contiguous()


def resize_mask(mask: torch.Tensor, width: int, height: int, method: str = "bilinear") -> torch.Tensor:
    """`[B, H, W]` -> `[B, height, width]`."""
    return resize_planes(mask.unsqueeze(1), width, height, method).squeeze(1)


def target_size(src_w: int, src_h: int, mode: str, width: int, height: int, factor: float) -> tuple[int, int]:
    """The output size of ImageScale; a zero side in `to_size` keeps the aspect ratio of the other."""
    if mode == "by_factor":
        if factor <= 0:
            raise lx.UserError("factor must be greater than 0")
        w, h = max(1, round(src_w * factor)), max(1, round(src_h * factor))
    elif mode == "to_size":
        if width <= 0 and height <= 0:
            raise lx.UserError("to_size needs a width or a height")
        w = width if width > 0 else max(1, round(src_w * height / src_h))
        h = height if height > 0 else max(1, round(src_h * width / src_w))
    else:
        raise lx.UserError(f"mode must be to_size or by_factor, got {mode!r}")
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


@lx.node(
    id="ImageScale",
    version="1.0",
    title="Scale image",
    category="image/transform",
    keywords=["ImageScale", "ImageScaleBy", "resize image", "scale image by", "Scale", "resize", "zoom"],
    description="Resize an image to a size or by a factor. Lanczos is exact (Pillow, in float); the other methods run "
                "on the device. A zero width or height in to_size keeps the aspect ratio; crop = center fills the "
                "box and trims the overflow. The optional mask is scaled with the image; with no mask the mask output "
                "is all ones.",
    inputs=[
        In("image", "Image"),
        In("mask", "Mask", optional=True, description="Scaled with the image and returned as the mask output."),
        In("mode", "String", default="by_factor", choices=["to_size", "by_factor"]),
        In("width", "Int", default=1024, min=0, max=16384, step=8),
        In("height", "Int", default=1024, min=0, max=16384, step=8),
        In("factor", "Float", default=2.0, min=0.05, max=16.0, step=0.05),
        In("method", "String", default="lanczos", choices=METHODS),
        In("crop", "String", default="none", choices=["none", "center"]),
    ],
    outputs=[Out("image", "Image"), Out("mask", "Mask")],
    device="any",
    comfy=lx.comfy("ImageScale", inputs={"upscale_method": "method"}, outputs=["image"], widgets=["method", "width", "height", "crop"]),
)
def image_scale(ctx: lx.Context, *, image, mask=None, mode, width, height, factor, method, crop) -> dict:
    if crop not in ("none", "center"):
        raise lx.UserError(f"crop must be none or center, got {crop!r}")
    src = rgb_of(image)
    w, h = target_size(src.shape[2], src.shape[1], mode, width, height, factor)
    if crop == "center" and mode == "by_factor":
        crop = "none"
    device = compute_device(ctx) if method != "lanczos" else torch.device("cpu")
    out = scale_to(src.to(device), w, h, method, crop).cpu()
    if mask is None:
        return {"image": lx.ImageValue(out), "mask": lx.MaskValue(torch.ones(out.shape[:3]))}
    m, _ = broadcast_batch(mask_of(mask), src[..., 0], "the mask and the image")
    if tuple(m.shape[1:]) != tuple(src.shape[1:3]):
        raise lx.UserError(f"the mask is {m.shape[2]}x{m.shape[1]}, the image {src.shape[2]}x{src.shape[1]}; they must be the same size")
    m = scale_to(m.unsqueeze(-1).to(device), w, h, method, crop)[..., 0].cpu()
    out, m = broadcast_batch(out, m, "the mask and the image")
    return {"image": lx.ImageValue(out.contiguous()), "mask": lx.MaskValue(m.contiguous())}
