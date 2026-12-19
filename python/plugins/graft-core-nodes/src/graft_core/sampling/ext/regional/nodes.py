"""Regional conditioning nodes (X2): Conditioning Set Mask / Area / Area (percent) and a rectangle mask; the sampler
composites the entries (`composite.py`)."""

from __future__ import annotations

from typing import Any

import graft as g
import torch
from graft import In, Out

from graft_core.family.registry import find_family
from graft_core.sampling.ext.regional import composite  # noqa: F401  (registers the sampler extension)

MAX_PIXELS = 16384
SET_COND_AREA = ["default", "mask_bounds"]


def _spatial(arch: str) -> int:
    family = find_family(arch)
    layout = family.layout(arch) if family is not None else None
    return int(getattr(layout, "spatial", 8) or 8)


def _copy(e: g.CondEntry) -> g.CondEntry:
    return g.CondEntry(cross_attn=e.cross_attn, pooled=e.pooled, extras=dict(e.extras or {}))


def _mask_tensor(mask: Any) -> torch.Tensor:
    t = torch.as_tensor(getattr(mask, "tensor", mask)).detach().float().cpu()
    if t.ndim < 2:
        raise g.UserError(f"mask: expected a mask of at least two dimensions, got shape {tuple(t.shape)}")
    return t.clamp(0.0, 1.0)


def _strength(strength: float) -> float:
    if not 0.0 <= float(strength) <= 10.0:
        raise g.UserError(f"strength must be within 0..10, got {strength}")
    return float(strength)


@g.node(
    id="ConditioningSetMask",
    version="1.0",
    title="Conditioning set mask",
    category="conditioning",
    keywords=["ConditioningSetMask", "regional prompt", "regional conditioning", "mask prompt", "two characters", "attention couple"],
    description="Limit a conditioning to a mask: at sampling its prediction counts only where the mask is (soft edges blend), "
                "with the given strength. Combine it with other masked prompts and one unmasked prompt (Combine "
                "conditioning): the unmasked one fills what the masks leave. On SD 1.x, SDXL, FLUX.1 and Z-Image the regions "
                "share one picture (each region's part reads its own prompt in attention). mask_bounds runs the model on the "
                "mask's bounding box only on other models (more detail for small regions); default lets it see the whole "
                "picture.",
    type_params={"A": g.arch()},
    inputs=[
        In("conditioning", "Conditioning<A>"),
        In("mask", "Mask"),
        In("strength", "Float", default=1.0, min=0.0, max=10.0, step=0.01, description="Weight of this prompt under its mask (1 = normal)."),
        In("set_cond_area", "String", default="default", choices=SET_COND_AREA),
    ],
    outputs=[Out("conditioning", "Conditioning<A>")],
    device="cpu",
    comfy=g.comfy("ConditioningSetMask", inputs={}, outputs=["conditioning"], widgets=["strength", "set_cond_area"]),
)
def conditioning_set_mask(ctx: g.Context, *, conditioning: g.ConditioningValue, mask: Any, strength: float = 1.0,
                          set_cond_area: str = "default") -> dict:
    if set_cond_area == "mask bounds":  # ComfyUI's spelling
        set_cond_area = "mask_bounds"
    if set_cond_area not in SET_COND_AREA:
        raise g.UserError(f"set_cond_area must be one of {SET_COND_AREA}, got {set_cond_area!r}")
    m, s = _mask_tensor(mask), _strength(strength)
    entries = []
    for e in conditioning.entries:
        e = _copy(e)
        e.mask, e.mask_strength, e.set_cond_area = m, s, set_cond_area
        entries.append(e)
    return {"conditioning": g.ConditioningValue(arch=conditioning.arch, entries=entries)}


def _set_area(conditioning: g.ConditioningValue, area: tuple[float, float, float, float], unit: str, strength: float) -> dict:
    s = _strength(strength)
    entries = []
    for e in conditioning.entries:
        e = _copy(e)
        e.area, e.area_unit, e.mask_strength = area, unit, s
        entries.append(e)
    return {"conditioning": g.ConditioningValue(arch=conditioning.arch, entries=entries)}


@g.node(
    id="ConditioningSetArea",
    version="1.0",
    title="Conditioning set area",
    category="conditioning",
    keywords=["ConditioningSetArea", "regional prompt", "area prompt", "area conditioning", "box prompt"],
    description="Limit a conditioning to a rectangle in pixels (x, y from the top left), with a soft edge. On SD 1.x, SDXL, "
                "FLUX.1 and Z-Image that part of the one picture reads this prompt in attention; on other models the model "
                "runs on that part and the result is pasted back. Combine it with an unmasked prompt (Combine conditioning) "
                "for the rest of the picture.",
    type_params={"A": g.arch()},
    inputs=[
        In("conditioning", "Conditioning<A>"),
        In("x", "Int", default=0, min=0, max=MAX_PIXELS, step=8, description="Left edge in pixels."),
        In("y", "Int", default=0, min=0, max=MAX_PIXELS, step=8, description="Top edge in pixels."),
        In("width", "Int", default=512, min=8, max=MAX_PIXELS, step=8),
        In("height", "Int", default=512, min=8, max=MAX_PIXELS, step=8),
        In("strength", "Float", default=1.0, min=0.0, max=10.0, step=0.01, description="Weight of this prompt in its area (1 = normal)."),
    ],
    outputs=[Out("conditioning", "Conditioning<A>")],
    device="cpu",
    comfy=g.comfy("ConditioningSetArea", inputs={}, outputs=["conditioning"], widgets=["width", "height", "x", "y", "strength"]),
)
def conditioning_set_area(ctx: g.Context, *, conditioning: g.ConditioningValue, x: int, y: int, width: int, height: int,
                          strength: float = 1.0) -> dict:
    if min(int(x), int(y)) < 0 or min(int(width), int(height)) < 1:
        raise g.UserError("x and y must be at least 0, width and height at least 1")
    s = _spatial(conditioning.arch)
    return _set_area(conditioning, (x / s, y / s, width / s, height / s), "latent", strength)


@g.node(
    id="ConditioningSetAreaPercent",
    version="1.0",
    title="Conditioning set area (percent)",
    category="conditioning",
    keywords=["ConditioningSetAreaPercent", "regional prompt", "area prompt", "left half", "right half"],
    description="Limit a conditioning to a rectangle given as fractions of the picture (0..1; x, y from the top left), so it "
                "fits any size, with a soft edge. On SD 1.x, SDXL, FLUX.1 and Z-Image that part of the one picture reads this "
                "prompt in attention; on other models the model runs on that part and the result is pasted back. Combine it "
                "with an unmasked prompt (Combine conditioning) for the rest of the picture.",
    type_params={"A": g.arch()},
    inputs=[
        In("conditioning", "Conditioning<A>"),
        In("x", "Float", default=0.0, min=0.0, max=1.0, step=0.01, description="Left edge as a fraction of the width, 0 to 1."),
        In("y", "Float", default=0.0, min=0.0, max=1.0, step=0.01, description="Top edge as a fraction of the height, 0 to 1."),
        In("width", "Float", default=0.5, min=0.0, max=1.0, step=0.01),
        In("height", "Float", default=1.0, min=0.0, max=1.0, step=0.01),
        In("strength", "Float", default=1.0, min=0.0, max=10.0, step=0.01, description="Weight of this prompt in its area (1 = normal)."),
    ],
    outputs=[Out("conditioning", "Conditioning<A>")],
    device="cpu",
    comfy=g.comfy("ConditioningSetAreaPercent", inputs={}, outputs=["conditioning"],
                  widgets=["width", "height", "x", "y", "strength"]),
)
def conditioning_set_area_percent(ctx: g.Context, *, conditioning: g.ConditioningValue, x: float, y: float, width: float,
                                  height: float, strength: float = 1.0) -> dict:
    vals = [float(v) for v in (x, y, width, height)]
    if not all(0.0 <= v <= 1.0 for v in vals):
        raise g.UserError("x, y, width and height are fractions of the picture: each within 0..1")
    return _set_area(conditioning, tuple(vals), "fraction", strength)  # type: ignore[arg-type]


@g.node(
    id="RectangleMask",
    version="1.0",
    title="Rectangle mask",
    category="mask",
    keywords=["SolidMask", "rectangle mask", "box mask", "left half", "right half", "region mask"],
    description="A mask of the given size that is 1 inside a rectangle (fractions of the size, x, y from the top left) and "
                "0 outside, with an optional soft edge in pixels: for regional prompts (Conditioning set mask) without "
                "painting a mask.",
    inputs=[
        In("width", "Int", default=1024, min=8, max=MAX_PIXELS, step=8),
        In("height", "Int", default=1024, min=8, max=MAX_PIXELS, step=8),
        In("x", "Float", default=0.0, min=0.0, max=1.0, step=0.01, description="Left edge as a fraction of the width, 0 to 1."),
        In("y", "Float", default=0.0, min=0.0, max=1.0, step=0.01, description="Top edge as a fraction of the height, 0 to 1."),
        In("rect_width", "Float", default=0.5, min=0.0, max=1.0, step=0.01),
        In("rect_height", "Float", default=1.0, min=0.0, max=1.0, step=0.01),
        In("feather", "Int", default=0, min=0, max=MAX_PIXELS),
    ],
    outputs=[Out("mask", "Mask")],
    device="cpu",
)
def rectangle_mask(ctx: g.Context, *, width: int, height: int, x: float, y: float, rect_width: float, rect_height: float,
                   feather: int = 0) -> dict:
    w, h = int(width), int(height)
    if min(w, h) < 1 or not all(0.0 <= float(v) <= 1.0 for v in (x, y, rect_width, rect_height)) or int(feather) < 0:
        raise g.UserError("width and height must be at least 1, x, y and the rectangle within 0..1, feather at least 0")
    x0, x1 = round(float(x) * w), round(min(1.0, float(x) + float(rect_width)) * w)
    y0, y1 = round(float(y) * h), round(min(1.0, float(y) + float(rect_height)) * h)
    m = torch.zeros((1, h, w))
    m[:, y0:y1, x0:x1] = 1.0
    f = int(feather)
    if f > 0:
        # distance to the rectangle's inner edges, ramped over f pixels (edges on the picture's border stay hard)
        ys, xs = torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32)
        ry = torch.ones(h) if y0 == 0 else ((ys - y0 + 1) / (f + 1)).clamp(0, 1)
        ry = ry if y1 == h else torch.minimum(ry, ((y1 - ys) / (f + 1)).clamp(0, 1))
        rx = torch.ones(w) if x0 == 0 else ((xs - x0 + 1) / (f + 1)).clamp(0, 1)
        rx = rx if x1 == w else torch.minimum(rx, ((x1 - xs) / (f + 1)).clamp(0, 1))
        m = m * (ry[:, None] * rx[None, :])[None]
    return {"mask": g.MaskValue(m)}
