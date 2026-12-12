"""CropToMask and StitchCrops: cut a padded, resized crop around a mask for a detail pass, and paste the
processed crop back into the original with a feathered mask."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import graft as lx
import torch
from graft import In, Out

from graft_core.image.scale import resize_image, resize_mask
from graft_core.image.tensors import MAX_SIDE, broadcast_batch, check_side, compute_device, mask_of, rgb_of
from graft_core.mask.grow import feather_mask

KIND = "graft.core.crop"


@lx.opaque(KIND)
@dataclass(frozen=True)
class CropRegion:
    """Where a crop came from: the source rectangle in the image, the size the crop was resized to and the size
    of the whole image. It crosses processes as JSON metadata only."""

    x: int
    y: int
    width: int
    height: int
    out_width: int
    out_height: int
    image_width: int
    image_height: int

    def to_bundle(self) -> tuple[dict[str, Any], dict[str, Any]]:
        return {}, dict(self.__dict__)

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> "CropRegion":
        try:
            return cls(**{k: int(meta[k]) for k in cls.__dataclass_fields__})
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"a crop region needs integer fields {list(cls.__dataclass_fields__)}") from exc


def mask_bounds(mask: torch.Tensor) -> tuple[int, int, int, int]:
    """Half-open bounding box (x0, y0, x1, y1) of the non-zero pixels of `[B, H, W]` over the whole batch."""
    rows = (mask > 0).any(dim=0)
    ys, xs = torch.nonzero(rows.any(dim=1))[:, 0], torch.nonzero(rows.any(dim=0))[:, 0]
    if ys.numel() == 0:
        raise lx.UserError("the mask is empty: there is nothing to crop to")
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def _square_span(lo: int, hi: int, side: int, limit: int) -> tuple[int, int]:
    """Grow [lo, hi) to `side` about its centre, then shift it inside [0, limit); a span longer than the limit is clipped."""
    side = min(side, limit)
    start = (lo + hi - side) // 2
    start = max(0, min(start, limit - side))
    return start, start + side


def crop_rect(bounds: tuple[int, int, int, int], padding: int, width: int, height: int) -> tuple[int, int, int, int]:
    """The padded bounding box widened to a square where the image allows, clamped to the image."""
    x0, y0, x1, y1 = bounds
    x0, y0, x1, y1 = max(0, x0 - padding), max(0, y0 - padding), min(width, x1 + padding), min(height, y1 + padding)
    side = max(x1 - x0, y1 - y0)
    x0, x1 = _square_span(x0, x1, side, width)
    y0, y1 = _square_span(y0, y1, side, height)
    return x0, y0, x1, y1


def output_size(w: int, h: int, target_side: int, multiple_of: int) -> tuple[int, int]:
    """Scale so the long side is `target_side` (0 keeps the size), each side rounded to a multiple (at least one)."""
    scale = target_side / max(w, h) if target_side > 0 else 1.0
    m = max(1, multiple_of)
    return max(m, round(w * scale / m) * m), max(m, round(h * scale / m) * m)


def crop_to_mask(image: torch.Tensor, mask: torch.Tensor, padding: int, target_side: int, multiple_of: int):
    """`image` `[B, H, W, 3]`, `mask` `[B, H, W]` (a batch of one repeats) -> (image crop, mask crop, region)."""
    h, w = image.shape[1:3]
    if tuple(mask.shape[1:]) != (h, w):
        mask = resize_mask(mask, w, h)
    image, mask = broadcast_batch(image, mask, "CropToMask")
    x0, y0, x1, y1 = crop_rect(mask_bounds(mask), padding, w, h)
    ow, oh = output_size(x1 - x0, y1 - y0, target_side, multiple_of)
    check_side(ow, oh, "the crop")
    region = CropRegion(x0, y0, x1 - x0, y1 - y0, ow, oh, w, h)
    img, msk = image[:, y0:y1, x0:x1], mask[:, y0:y1, x0:x1]
    if (ow, oh) != (x1 - x0, y1 - y0):
        upscaling = ow * oh > (x1 - x0) * (y1 - y0)
        img = resize_image(img, ow, oh, "bicubic" if upscaling else "lanczos")
        msk = resize_mask(msk, ow, oh)
    return img.clamp(0.0, 1.0).contiguous(), msk.clamp(0.0, 1.0).contiguous(), region


def paste_crop(base: torch.Tensor, crop: torch.Tensor, mask: torch.Tensor, region: CropRegion, feather: int) -> torch.Tensor:
    """Resize the processed `crop` back to the region, soften `mask` by `feather` pixels (in image pixels) and blend."""
    if (region.image_width, region.image_height) != tuple(reversed(base.shape[1:3])):
        raise lx.UserError(f"the crop was cut from a {region.image_width}x{region.image_height} image but the base is "
                           f"{base.shape[2]}x{base.shape[1]}")
    size = (region.width, region.height)
    if crop.shape[2] != size[0] or crop.shape[1] != size[1]:
        crop = resize_image(crop, *size, "bicubic" if size[0] * size[1] > crop.shape[1] * crop.shape[2] else "lanczos")
    if mask.shape[2] != size[0] or mask.shape[1] != size[1]:
        mask = resize_mask(mask, *size)
    crop, mask = broadcast_batch(crop, mask, "StitchCrops")
    alpha = feather_mask(mask.clamp(0.0, 1.0), feather)
    base, crop = broadcast_batch(base, crop, "StitchCrops")
    alpha, _ = broadcast_batch(alpha, base[..., 0], "StitchCrops")
    out = base.clone()
    x0, y0 = region.x, region.y
    window = out[:, y0 : y0 + size[1], x0 : x0 + size[0]]
    out[:, y0 : y0 + size[1], x0 : x0 + size[0]] = window + (crop.clamp(0.0, 1.0) - window) * alpha.unsqueeze(-1)
    return out


def as_list(value: Any) -> list:
    return list(value) if isinstance(value, (list, tuple)) else [value]


@lx.node(
    id="CropToMask",
    version="1.0",
    title="Crop to mask",
    category="detail/crop-stitch",
    keywords=["InpaintCrop", "crop by mask", "cropped inpainting", "crop for inpaint"],
    description="Cut the part of the image around a mask (its bounding box plus padding, widened to a square where the "
                "image allows) and resize it so its long side is the target side, each side a multiple of `multiple_of`. "
                "Returns the crop, the mask cut the same way and the crop region for StitchCrops. An empty mask is an error.",
    inputs=[
        In("image", "Image"),
        In("mask", "Mask"),
        In("padding", "Int", default=32, min=0, max=MAX_SIDE),
        In("target_side", "Int", default=1024, min=0, max=MAX_SIDE, step=8, description="Long side of the crop in pixels; 0 keeps the cut size."),
        In("multiple_of", "Int", default=8, min=1, max=256, advanced=True),
    ],
    outputs=[Out("image", "Image"), Out("mask", "Mask"), Out("crop", f"Opaque<{KIND}>")],
    device="cpu",
)
def crop_to_mask_node(ctx: lx.Context, *, image, mask, padding, target_side, multiple_of) -> dict:
    img, msk, region = crop_to_mask(rgb_of(image), mask_of(mask), padding, target_side, multiple_of)
    ctx.log.info("crop %dx%d at (%d, %d) -> %dx%d", region.width, region.height, region.x, region.y, region.out_width, region.out_height)
    return {"image": lx.ImageValue(img), "mask": lx.MaskValue(msk), "crop": region}


@lx.node(
    id="StitchCrops",
    version="1.0",
    title="Stitch crops",
    category="detail/crop-stitch",
    keywords=["InpaintStitch", "stitch crop", "paste back", "stitch"],
    description="Paste processed crops back into the base image, each resized to the region it was cut from and blended "
                "with its mask softened by `feather` pixels. The three lists pair up by position; an empty list leaves "
                "the base unchanged.",
    inputs=[
        In("base", "Image"),
        In("images", "List<Image>"),
        In("masks", "List<Mask>"),
        In("crops", f"List<Opaque<{KIND}>>"),
        In("feather", "Int", default=16, min=0, max=1024),
    ],
    outputs=[Out("image", "Image")],
    device="any",
)
def stitch_crops(ctx: lx.Context, *, base, images, masks, crops, feather) -> dict:
    images, masks, crops = as_list(images), as_list(masks), as_list(crops)
    if not len(images) == len(masks) == len(crops):
        raise lx.UserError(f"images, masks and crops must pair up, got {len(images)}, {len(masks)} and {len(crops)}")
    device = compute_device(ctx)
    out = rgb_of(base, "base").to(device)
    for i, (img, msk, region) in enumerate(zip(images, masks, crops)):
        ctx.check_cancelled()
        out = paste_crop(out, rgb_of(img, f"images[{i}]").to(device), mask_of(msk, f"masks[{i}]").to(device), region, feather)
    return {"image": lx.ImageValue(out.cpu())}
