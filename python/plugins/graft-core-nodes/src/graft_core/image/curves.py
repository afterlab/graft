"""Curves: a tone curve node with master, red, green and blue curves (control points, monotone cubic)."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.image.curve import apply_curve, parse_curve
from graft_core.image.tensors import compute_device, rgb_of


@g.node(
    id="Curves",
    version="1.0",
    title="Curves",
    category="image/adjust",
    keywords=["tone curve", "color curves", "levels curve", "rgb curves", "contrast curve", "s-curve"],
    description="Tone curves. The curve is a list of [x, y] control points in 0..1 (the master curve), or an object with "
                "any of master, r, g and b; the master curve runs first, then each colour channel's own curve. Points "
                "are joined by a monotone cubic, so a curve never overshoots. `strength` mixes with the original.",
    inputs=[
        In("image", "Image"),
        In("curve", "String", default='{"master": [[0, 0], [1, 1]]}', widget=g.w.curve("rgb"),
           description="Control points as JSON: [[x, y], ...] or {\"master\": [...], \"r\": [...], \"g\": [...], \"b\": [...]}."),
        In("strength", "Float", default=1.0, min=0.0, max=1.0, step=0.01, widget=g.w.slider(), description="Share of the result, 0 to 1 (0 = the original)."),
    ],
    outputs=[Out("image", "Image")],
    device="any",
)
def curves(ctx: g.Context, *, image, curve, strength) -> dict:
    x = rgb_of(image).to(compute_device(ctx))
    out = apply_curve(x.clamp(0.0, 1.0), parse_curve(curve))
    return {"image": g.ImageValue((x + (out - x) * strength).clamp(0.0, 1.0).cpu())}
