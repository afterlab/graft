"""Transparency nodes. Graft has no RGBA image type: an image is straight RGB and its alpha travels as a Mask
(1 = opaque), see docs/contracts/types.md. JoinImageAlpha, Premultiply and Unpremultiply work on that pair."""

from __future__ import annotations

import graft as g
import torch
import torch.nn.functional as F
from graft import In, Out

from graft_core.image.scale import resize_mask
from graft_core.image.tensors import broadcast_batch, mask_of, rgb_of

BACKGROUNDS = ["none", "colour", "image"]


def fit_alpha(mask: torch.Tensor, batch: int, h: int, w: int) -> torch.Tensor:
    """Alpha `[B, H, W]` in 0..1 for an image of that size: a mask of another size is resampled, a batch of one repeats."""
    m = mask_of(mask)
    if tuple(m.shape[1:]) != (h, w):
        m = resize_mask(m, w, h)
    if m.shape[0] != batch:
        if m.shape[0] != 1:
            raise g.UserError(f"the alpha mask has {m.shape[0]} frames but the image has {batch} (a mask of 1 repeats)")
        m = m.expand(batch, h, w)
    return m.clamp(0.0, 1.0)


def parse_colour(text: str) -> tuple[float, float, float]:
    s = (text or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    try:
        if len(s) != 6:
            raise ValueError(s)
        return tuple(int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]
    except ValueError:
        raise g.UserError(f"colour must be a hex value such as #ff8800, got {text!r}") from None


def _box(x: torch.Tensor, r: int) -> torch.Tensor:
    """Box blur of radius `r` over `[B, C, H, W]` with replicated edges."""
    r = max(0, min(r, min(x.shape[-2:]) - 1))
    if r == 0:
        return x
    x = F.pad(x, (r, r, r, r), mode="replicate")
    return F.avg_pool2d(x, 2 * r + 1, stride=1)


def estimate_foreground(image: torch.Tensor, alpha: torch.Tensor, radii: tuple[int, int] = (45, 6)) -> torch.Tensor:
    """Remove the background colour that bleeds into semi-transparent edge pixels (blur-fusion foreground estimation,
    Germer et al. 2020): `image` `[B, H, W, 3]`, `alpha` `[B, H, W]`; the result is the straight foreground colour."""
    img = image.permute(0, 3, 1, 2)
    a = alpha.unsqueeze(1)
    fg, bg = img, img
    for r in radii:
        ba = _box(a, r)
        mean_f = _box(fg * a, r) / (ba + 1e-5)
        mean_b = _box(bg * (1.0 - a), r) / ((1.0 - ba) + 1e-5)
        fg_new = (mean_f + a * (img - a * mean_f - (1.0 - a) * mean_b)).clamp(0.0, 1.0)
        bg_new = (mean_b + (1.0 - a) * (img - a * mean_f - (1.0 - a) * mean_b)).clamp(0.0, 1.0)
        fg, bg = fg_new, bg_new
    # Fully opaque pixels keep their own colour.
    fg = torch.where(a >= 1.0, img, fg)
    return fg.permute(0, 2, 3, 1).contiguous()


def premultiply(image: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    return image * alpha.unsqueeze(-1)


def unpremultiply(image: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Divide colour by alpha where alpha > 0; fully transparent pixels keep their colour."""
    a = alpha.unsqueeze(-1)
    return torch.where(a > 0.0, (image / a.clamp_min(1e-8)).clamp(0.0, 1.0), image)


@g.node(
    id="JoinImageAlpha",
    version="1.1",
    title="Join image and alpha",
    category="image/blend",
    keywords=["alpha", "transparent", "rgba", "background", "composite on colour", "cut out"],
    description="Combine an image with an alpha mask (1 = opaque). With background 'none' the pair is kept (the image is "
                "resized-free, the mask is resampled to its size); 'colour' or 'image' composes the cut-out onto that "
                "background and returns an opaque result. Decontaminate removes the old background colour from soft edges.",
    inputs=[
        In("image", "Image"),
        In("mask", "Mask", description="Alpha: 1 = opaque, 0 = transparent."),
        In("background", "String", default="none", choices=BACKGROUNDS),
        In("color", "String", default="#ffffff", description="Hex colour used when background is 'colour'.", was=["colour"]),
        In("background_image", "Image", optional=True, description="Used when background is 'image'; resampled to the image's size."),
        In("decontaminate", "Bool", default=False, advanced=True,
           description="Estimate the foreground colour of soft edges so they carry no halo of the old background."),
    ],
    outputs=[Out("image", "Image"), Out("mask", "Mask")],
    device="cpu",
    comfy=None,
)
def join_image_alpha(ctx: g.Context, *, image, mask, background, color, background_image, decontaminate) -> dict:
    if background not in BACKGROUNDS:
        raise g.UserError(f"background must be one of {BACKGROUNDS}, got {background!r}")
    img = rgb_of(image)
    b, h, w, _ = img.shape
    alpha = fit_alpha(mask, b, h, w)
    if decontaminate:
        img = estimate_foreground(img, alpha)
    if background == "none":
        return {"image": g.ImageValue(img), "mask": g.MaskValue(alpha.contiguous())}
    if background == "colour":
        bg = torch.tensor(parse_colour(color), dtype=img.dtype).view(1, 1, 1, 3).expand_as(img)
    else:
        if background_image is None:
            raise g.UserError("background 'image' needs the background_image input")
        bg = rgb_of(background_image, "background_image")
        if tuple(bg.shape[1:3]) != (h, w):
            bg = F.interpolate(bg.permute(0, 3, 1, 2), size=(h, w), mode="bilinear", align_corners=False,
                               antialias=True).permute(0, 2, 3, 1)
        bg, img = broadcast_batch(bg, img, "JoinImageAlpha")
        alpha = fit_alpha(alpha, img.shape[0], h, w)
    out = img * alpha.unsqueeze(-1) + bg * (1.0 - alpha.unsqueeze(-1))
    return {"image": g.ImageValue(out.clamp(0.0, 1.0)), "mask": g.MaskValue(torch.ones_like(alpha))}


@g.node(
    id="Premultiply",
    version="1.0",
    title="Premultiply alpha",
    category="image/blend",
    keywords=["premultiply", "premultiplied alpha", "multiply by alpha"],
    description="Multiply the colour by the alpha mask. Images in Graft are straight (not premultiplied) by default; use "
                "this before an operation that expects premultiplied colour.",
    inputs=[In("image", "Image"), In("mask", "Mask", description="Alpha: 1 = opaque.")],
    outputs=[Out("image", "Image")],
    device="cpu",
    comfy=None,
)
def premultiply_node(ctx: g.Context, *, image, mask) -> dict:
    img = rgb_of(image)
    return {"image": g.ImageValue(premultiply(img, fit_alpha(mask, img.shape[0], *img.shape[1:3])))}


@g.node(
    id="Unpremultiply",
    version="1.0",
    title="Unpremultiply alpha",
    category="image/blend",
    keywords=["unpremultiply", "straight alpha", "divide by alpha"],
    description="Divide the colour by the alpha mask where alpha is above zero (the inverse of Premultiply).",
    inputs=[In("image", "Image"), In("mask", "Mask", description="Alpha: 1 = opaque.")],
    outputs=[Out("image", "Image")],
    device="cpu",
    comfy=None,
)
def unpremultiply_node(ctx: g.Context, *, image, mask) -> dict:
    img = rgb_of(image)
    return {"image": g.ImageValue(unpremultiply(img, fit_alpha(mask, img.shape[0], *img.shape[1:3])))}
