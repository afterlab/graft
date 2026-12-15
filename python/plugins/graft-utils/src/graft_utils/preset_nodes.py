"""Resolution and Style presets: a width and height valid for a model family, and prompt styles kept as data files.

The family table is data/resolution_families.json (pixel multiple and default size per family); each style is one JSON file
in data/styles/ with a title, a prompt template (`{prompt}` is replaced by the prompt) and a negative prompt. Add a file to
add a style; the choice list is read when the pack loads.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import graft as g
from graft import In, Out

DATA = Path(__file__).resolve().parent / "data"
FAMILIES: dict[str, dict] = json.loads((DATA / "resolution_families.json").read_text(encoding="utf-8"))
STYLES: dict[str, dict] = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((DATA / "styles").glob("*.json"))}
ASPECTS = {"1:1": (1, 1), "4:5": (4, 5), "5:4": (5, 4), "3:4": (3, 4), "4:3": (4, 3), "2:3": (2, 3), "3:2": (3, 2),
           "9:16": (9, 16), "16:9": (16, 9), "2.39:1": (239, 100), "1.85:1": (185, 100)}
MAX_SIDE = 16384


def _round(v: float, multiple: int) -> int:
    return max(multiple, min(MAX_SIDE // multiple * multiple, int(round(v / multiple)) * multiple))


def resolution(aspect: float, megapixels: float, multiple: int) -> tuple[int, int]:
    """Width and height (both multiples of `multiple`) closest to `megapixels` times 1024x1024 pixels at width / height = `aspect`."""
    pixels = megapixels * 1024 * 1024
    return _round(math.sqrt(pixels * aspect), multiple), _round(math.sqrt(pixels / aspect), multiple)


@g.node(
    id="ResolutionPreset", version="1.0", title="Resolution preset",
    category="image/size",
    keywords=["aspect ratio", "image size", "width height", "megapixels", "bucket", "resolution"],
    description="Width and height for a model family from an aspect ratio and a size in megapixels (1 = 1024x1024 pixels), both sides rounded to the "
                "family's pixel multiple (8 for SD 1.5 and SDXL, 16 for the transformer families). Megapixels 0 uses the family's "
                "own size. Connect an image to `match input` to take its aspect ratio instead. `custom` family uses the multiple "
                "below. Feed the outputs to Empty latent's width and height.",
    inputs=[
        In("family", "String", default="sdxl", choices=[*FAMILIES, "custom"]),
        In("aspect", "String", default="1:1", choices=list(ASPECTS)),
        In("portrait", "Bool", default=False, description="Swap width and height of the chosen aspect."),
        In("megapixels", "Float", default=0.0, min=0.0, max=64.0, step=0.05, description="0 = the family's own size."),
        In("multiple", "Int", default=16, min=1, max=128, advanced=True, description="Pixel multiple of the custom family."),
        In("match_input", "Image", optional=True, label="match input", description="Take the aspect ratio from this image (its size is not used)."),
    ],
    outputs=[Out("width", "Int"), Out("height", "Int")],
    device="cpu",
)
def resolution_preset(ctx: g.Context, *, family, aspect, portrait, megapixels, multiple, match_input) -> dict:
    if family == "custom":
        mult, default_mp = int(multiple), 1.0
    else:
        if family not in FAMILIES:
            raise g.UserError(f"unknown family {family!r}")
        mult, default_mp = int(FAMILIES[family]["multiple"]), float(FAMILIES[family]["megapixels"])
    if match_input is not None:
        t = match_input.tensor if isinstance(match_input, g.ImageValue) else match_input
        if t.ndim < 3:
            raise g.UserError("match input must be an image")
        h, w = (int(n) for n in t.shape[-3:-1])
        ratio = w / h
    else:
        if aspect not in ASPECTS:
            raise g.UserError(f"unknown aspect {aspect!r}")
        n, d = ASPECTS[aspect]
        ratio = d / n if portrait else n / d
    width, height = resolution(ratio, float(megapixels) or default_mp, mult)
    return {"width": width, "height": height}


@g.node(
    id="StylePreset", version="1.0", title="Style preset",
    category="text/select",
    keywords=["style", "prompt style", "prompt template", "negative prompt"],
    description="Wrap a prompt in a named style (a template with a negative prompt). The styles are the JSON files in the pack's "
                "data/styles folder. Your own negative prompt, if given, is placed before the style's.",
    inputs=[
        In("prompt", "String", default="", multiline=True),
        In("style", "String", default="photographic", choices=list(STYLES)),
        In("negative", "String", default="", multiline=True, optional=True, description="Added before the style's negative prompt."),
    ],
    outputs=[Out("positive", "String"), Out("negative", "String")],
    device="cpu",
)
def style_preset(ctx: g.Context, *, prompt, style, negative) -> dict:
    if style not in STYLES:
        raise g.UserError(f"unknown style {style!r}")
    spec = STYLES[style]
    positive = spec["prompt"].replace("{prompt}", prompt.strip()) if prompt.strip() else spec["prompt"].replace("{prompt}", "").strip(" ,")
    neg = ", ".join(s for s in ((negative or "").strip(), spec["negative"]) if s)
    return {"positive": positive, "negative": neg}
