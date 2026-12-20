"""Image blend and colour nodes: Blend, Color Ramp, Levels and Split Toning (colour correction is graft.core's ColorAdjust).

Logic ported from the MIT-licensed isekai-comfy-node pack (see NOTICE). Blend runs in float on graft.core's compositing
blend modes; the colour nodes work on 8-bit RGB frames through Pillow and numpy. Every node processes the whole batch.
"""

from __future__ import annotations

import graft as g
import numpy as np
from graft import In, Out
from PIL import Image

from graft_core.toolkit.images import composite, resize_image, broadcast_batch, rgb_of
from graft_utils.common import map_frames, slider

BLEND_MODES = ["normal", "multiply", "screen", "add", "subtract", "difference", "lighten", "darken"]


@g.node(
    id="Blend", version="1.1", title="Blend images",
    category="image/blend",
    keywords=["blend", "mix", "multiply", "screen", "overlay", "ImageBlend", "layer blend"],
    device="cpu", description="Blend the whole of image B over image A with a blend mode and an opacity, in float. "
    "B is resized to A with Lanczos when the sizes differ; a batch of one repeats against a longer batch. "
    "To place a smaller image at a position or through a mask, use Paste image.",
    inputs=[In("image_a", "Image", label="image A"), In("image_b", "Image", label="image B"),
            In("blend", "String", default="normal", choices=BLEND_MODES, label="blend mode", was=["blend_mode"]),
            In("opacity", "Float", default=1.0, min=0.0, max=1.0, step=0.01, widget=slider(), description="0 (only the first image) to 1.")],
    outputs=[Out("image", "Image")],
)
def blend(ctx: g.Context, *, image_a, image_b, blend, opacity) -> dict:
    if blend not in BLEND_MODES:
        raise g.UserError(f"blend must be one of {BLEND_MODES}, got {blend!r}")
    a, b = broadcast_batch(rgb_of(image_a, "image_a"), rgb_of(image_b, "image_b"), "Blend")
    h, w = a.shape[1:3]
    if tuple(b.shape[1:3]) != (h, w):
        b = resize_image(b, w, h, "lanczos")
    return {"image": g.ImageValue(composite(a, b, 0, 0, blend=blend, opacity=float(opacity)))}


RAMPS = {
    "cool_to_warm": ((0, 100, 200), (200, 100, 0)),
    "blue_to_yellow": ((0, 50, 200), (255, 255, 0)),
    "purple_to_orange": ((100, 0, 200), (255, 150, 0)),
    "grayscale": ((0, 0, 0), (255, 255, 255)),
}


@g.node(
    id="ColorRamp", version="1.0", title="Color ramp",
    category="image/adjust",
    keywords=["gradient map", "color gradient"],
    device="cpu", description="Map the brightness (mean of R, G and B) of the image onto a two-colour "
    "ramp. Intensity mixes the mapped result with the original.",
    inputs=[In("image", "Image"), In("preset", "String", default="cool_to_warm", choices=list(RAMPS)),
            In("intensity", "Float", default=1.0, min=0.0, max=1.0, step=0.01, widget=slider(), description="Share of the result, 0 to 1 (0 = the original).")],
    outputs=[Out("image", "Image")],
)
def color_ramp(ctx: g.Context, *, image, preset, intensity) -> dict:
    start, end = (np.array(c, dtype=np.float32) for c in RAMPS[preset])

    def run(img: Image.Image) -> Image.Image:
        arr = np.asarray(img, dtype=np.float32)
        lum = arr.mean(axis=2, keepdims=True) / 255.0
        mapped = start + (end - start) * lum
        if intensity < 1.0:
            mapped = arr * (1 - intensity) + mapped * intensity
        return Image.fromarray(np.clip(mapped, 0, 255).astype(np.uint8))
    return {"image": map_frames(ctx, image, run)}


@g.node(
    id="SimpleLevels", version="1.0", title="Levels",
    category="image/adjust",
    keywords=["levels", "black point", "white point", "gamma"],
    device="cpu", description="Input black point, white point and gamma: (x - black) / (white - black), clipped to 0..1, "
    "then x ** (1 / gamma). For a free tone curve, use Curves.",
    inputs=[In("image", "Image"),
            In("black_point", "Float", default=0.0, min=0.0, max=0.99, step=0.01, widget=slider(), label="black point"),
            In("white_point", "Float", default=1.0, min=0.01, max=1.0, step=0.01, widget=slider(), label="white point"),
            In("gamma", "Float", default=1.0, min=0.1, max=3.0, step=0.01, widget=slider())],
    outputs=[Out("image", "Image")],
)
def levels(ctx: g.Context, *, image, black_point, white_point, gamma) -> dict:
    if white_point <= black_point:
        raise g.UserError("white_point must be greater than black_point")

    def run(img: Image.Image) -> Image.Image:
        arr = (np.asarray(img, dtype=np.float32) / 255.0 - black_point) / (white_point - black_point)
        arr = np.clip(arr, 0, 1)
        if gamma != 1.0:
            arr = np.power(arr, 1.0 / gamma)
        return Image.fromarray((arr * 255).astype(np.uint8))
    return {"image": map_frames(ctx, image, run)}


TINTS = {"warm": (255, 200, 150), "cool": (150, 200, 255), "yellow": (255, 255, 0), "blue": (0, 100, 255),
         "red": (255, 100, 100), "green": (100, 255, 100)}


@g.node(
    id="SplitToning", version="1.0", title="Split toning",
    category="image/adjust",
    keywords=["shadows highlights tint", "color grade", "toning"],
    device="cpu", description="Tint the highlights and the shadows with different colours. Pixels "
    "whose luminance is above the balance are highlights, the rest are shadows; intensity is how far each pixel moves to its tint.",
    inputs=[In("image", "Image"),
            In("highlight_color", "String", default="warm", choices=list(TINTS), label="highlight color"),
            In("shadow_color", "String", default="cool", choices=list(TINTS), label="shadow color"),
            In("intensity", "Float", default=0.3, min=0.0, max=1.0, step=0.01, widget=slider(), description="Strength of the tint, 0 to 1."),
            In("balance", "Float", default=0.5, min=0.0, max=1.0, step=0.01, widget=slider())],
    outputs=[Out("image", "Image")],
)
def split_toning(ctx: g.Context, *, image, highlight_color, shadow_color, intensity, balance) -> dict:
    hi, lo = np.array(TINTS[highlight_color], dtype=np.float32), np.array(TINTS[shadow_color], dtype=np.float32)

    def run(img: Image.Image) -> Image.Image:
        arr = np.asarray(img, dtype=np.float32)
        lum = arr @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        bright = ((lum / 255.0) > balance)[..., None]
        amount = intensity
        tint = np.where(bright, hi, lo)
        return Image.fromarray(np.clip(arr * (1 - amount) + tint * amount, 0, 255).astype(np.uint8))
    return {"image": map_frames(ctx, image, run)}
