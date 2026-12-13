"""ColorAdjust: exposure, temperature/tint, brightness, contrast, gamma, saturation, hue, sharpness and a tone curve.

Every control is neutral at its default, and a neutral stage is skipped, so default settings return the input
bit for bit. Order: exposure, temperature and tint, brightness, contrast, gamma, saturation and hue, sharpness, curve,
then the result is clamped to 0..1 (intermediate values may leave the range).
"""

from __future__ import annotations

import math

import graft as lx
import torch
import torch.nn.functional as F
from graft import In, Out

from graft_core.image.curve import apply_curve, parse_curve
from graft_core.image.tensors import compute_device, rgb_of

LUMA = (0.2126, 0.7152, 0.0722)
WARMTH = 0.25  # how far temperature / tint = +-1 scales red and blue (green for tint)
SMOOTH = torch.tensor([[1.0, 1.0, 1.0], [1.0, 5.0, 1.0], [1.0, 1.0, 1.0]]) / 13.0  # the smoothing kernel of Pillow's sharpness


def sharpen(x: torch.Tensor, amount: float) -> torch.Tensor:
    """`[B, H, W, 3]` mixed with its 3x3 smoothed copy: 0 is the smoothed image, 1 the input, 2 twice the detail."""
    planes = x.permute(0, 3, 1, 2)
    kernel = SMOOTH.to(x.device, x.dtype).expand(3, 1, 3, 3)
    soft = F.conv2d(F.pad(planes, (1, 1, 1, 1), mode="replicate"), kernel, groups=3)
    return (soft + (planes - soft) * amount).permute(0, 2, 3, 1)


def hue_matrix(degrees: float) -> torch.Tensor:
    """Rotation of the chroma plane in YIQ as an RGB -> RGB matrix (luma is preserved)."""
    to_yiq = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], dtype=torch.float64)
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    rot = torch.tensor([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=torch.float64)
    return (torch.linalg.inv(to_yiq) @ rot @ to_yiq).float()


def adjust(image: torch.Tensor, *, exposure: float = 0.0, temperature: float = 0.0, tint: float = 0.0, brightness: float = 0.0,
           contrast: float = 1.0, gamma: float = 1.0, saturation: float = 1.0, hue: float = 0.0, sharpness: float = 1.0,
           curve: str = "") -> torch.Tensor:
    """`image` is `[B, H, W, 3]` in 0..1; see the module doc for the stages."""
    curves = parse_curve(curve)
    x = image
    if exposure:
        x = x * (2.0 ** exposure)
    if temperature or tint:
        gains = torch.tensor([1.0 + WARMTH * temperature, 1.0 - WARMTH * tint, 1.0 - WARMTH * temperature], device=x.device)
        x = x * gains
    if brightness:
        x = x + brightness
    if contrast != 1.0:
        x = (x - 0.5) * contrast + 0.5
    if gamma != 1.0:
        x = x.clamp_min(0.0) ** (1.0 / gamma)
    if hue:
        x = x @ hue_matrix(hue).to(x.device).T
    if saturation != 1.0:
        luma = (x * torch.tensor(LUMA, device=x.device)).sum(-1, keepdim=True)
        x = luma + (x - luma) * saturation
    if sharpness != 1.0:
        x = sharpen(x, sharpness)
    x = apply_curve(x.clamp(0.0, 1.0), curves) if curves else x
    return x.clamp(0.0, 1.0)


@lx.node(
    id="ColorAdjust",
    version="1.0",
    title="Adjust colors",
    category="image/adjust",
    keywords=["brightness", "contrast", "saturation", "hue", "gamma", "exposure", "sharpness", "color adjust",
              "SimpleColorAdjust", "color correct"],
    description="Basic colour correction. Exposure is in stops, hue in degrees; temperature (warm +) and tint (magenta +) "
                "scale red/blue and green; contrast pivots on mid grey; saturation works on Rec. 709 luma; sharpness "
                "mixes with a 3x3 smoothed copy (0 soft, 1 unchanged, 2 sharper). The optional curve is a master tone "
                "curve (control points, evaluated as a monotone cubic).",
    inputs=[
        In("image", "Image"),
        In("exposure", "Float", default=0.0, min=-5.0, max=5.0, step=0.05, widget=lx.w.slider()),
        In("brightness", "Float", default=0.0, min=-1.0, max=1.0, step=0.01, widget=lx.w.slider()),
        In("contrast", "Float", default=1.0, min=0.0, max=3.0, step=0.01, widget=lx.w.slider()),
        In("saturation", "Float", default=1.0, min=0.0, max=3.0, step=0.01, widget=lx.w.slider()),
        In("gamma", "Float", default=1.0, min=0.1, max=5.0, step=0.01, widget=lx.w.slider()),
        In("hue", "Float", default=0.0, min=-180.0, max=180.0, step=1.0, widget=lx.w.slider()),
        In("temperature", "Float", default=0.0, min=-1.0, max=1.0, step=0.01, widget=lx.w.slider()),
        In("tint", "Float", default=0.0, min=-1.0, max=1.0, step=0.01, widget=lx.w.slider()),
        In("sharpness", "Float", default=1.0, min=0.0, max=2.0, step=0.01, widget=lx.w.slider()),
        In("curve", "String", default="", widget=lx.w.curve("rgb"), description="Curve control points as JSON; empty = no curve."),
    ],
    outputs=[Out("image", "Image")],
    device="any",
)
def color_adjust(ctx: lx.Context, *, image, exposure, brightness, contrast, saturation, gamma, hue, temperature, tint, curve,
                 sharpness=1.0) -> dict:
    if gamma <= 0:
        raise lx.UserError("gamma must be greater than 0")
    out = adjust(rgb_of(image).to(compute_device(ctx)), exposure=exposure, temperature=temperature, tint=tint,
                 brightness=brightness, contrast=contrast, gamma=gamma, saturation=saturation, hue=hue, sharpness=sharpness, curve=curve)
    return {"image": lx.ImageValue(out.cpu())}
