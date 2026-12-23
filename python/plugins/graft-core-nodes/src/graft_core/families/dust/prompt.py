"""The prompt of Dust's model card: a fixed system turn, a user turn of a one-line JSON header, a blank line, then up to four
picture placeholders or the text, and the assistant turn the program follows. Pictures are flattened on white and fitted to
at most 512 x 512 pixels, sides multiples of 32. Adapted from Sandflow-ai/comfyui-dust generate/prompt.py and generate/views.py
(Apache-2.0, from Sandflow's evaluation harness; SOURCE.md)."""

from __future__ import annotations

import json
import math
import re
from typing import Any

SYSTEM = "You are a Sandflow 3D model."
IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
IMAGE_PAD = "<|image_pad|>"
FORMS = ("parts", "flat")
MAX_VIEWS = 4
PIXELS = 512 * 512
MULTIPLE = 32
# The temperatures of the attempts: greedy first, then 0.2 up to 0.6, as the card advises when a program does not run.
TEMPERATURES = (0.0, 0.2, 0.4, 0.6)


def number(x: float) -> int | float:
    """A number as the card writes it: integers without a decimal point."""
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"{x} is not a size")
    return int(x) if x.is_integer() else x


def parse_bbox(text: str) -> tuple[list, list] | None:
    """`min_x min_y min_z max_x max_y max_z` in millimetres (commas or spaces between them); empty is none."""
    words = [w for w in re.split(r"[\s,;]+", (text or "").strip().strip("[](){}")) if w]
    if not words:
        return None
    try:
        values = [number(w) for w in words]
    except ValueError as err:
        raise ValueError(f"bbox takes six numbers in millimetres (min x y z, then max x y z), not {text!r}") from err
    if len(values) != 6:
        raise ValueError(f"bbox takes six numbers in millimetres (min x y z, then max x y z), got {len(values)}")
    low, high = values[:3], values[3:]
    if any(b <= a for a, b in zip(low, high)):
        raise ValueError(f"bbox: each max must be larger than its min, got min {low} and max {high}")
    return low, high


def header(form: str = "parts", joints: bool = False, *, bbox: tuple[list, list] | None = None, largest_dimension: float = 0) -> str:
    """The one-line JSON header, keys in the card's order: task, lang, version, form, joints, then bbox or largest_dimension."""
    if form not in FORMS:
        raise ValueError(f"form is parts or flat, not {form!r}")
    if bbox is not None and largest_dimension:
        raise ValueError("give the size as bbox or as largest_dimension, not both: Dust reads one of them")
    head: dict[str, Any] = {"task": "generate", "lang": "sand3d", "version": "1.x.x", "form": form, "joints": bool(joints)}
    if bbox is not None:
        head["bbox"] = {"min": [number(v) for v in bbox[0]], "max": [number(v) for v in bbox[1]]}
    elif largest_dimension:
        if largest_dimension < 0:
            raise ValueError(f"largest_dimension is a length in millimetres, not {largest_dimension}")
        head["largest_dimension"] = number(largest_dimension)
    return json.dumps(head, separators=(",", ":"), ensure_ascii=False)


def prompt(head: str, views: int = 0, text: str = "") -> str:
    """The whole prompt as the model reads it (system and user turns, then the assistant turn the program follows)."""
    if views and text.strip():
        raise ValueError("Dust takes pictures or a text, not both")
    if not 0 <= views <= MAX_VIEWS:
        raise ValueError(f"Dust takes 1 to {MAX_VIEWS} pictures, got {views}")
    body = "\n".join([IMAGE] * views) or text.strip()
    if not body:
        raise ValueError("Dust needs a picture or a text")
    user = head + "\n\n" + body
    return f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


def fit_size(width: int, height: int) -> tuple[int, int]:
    """Width and height of a fitted picture: sides rounded to multiples of 32, scaled down to at most 512 x 512 pixels."""
    if min(width, height) <= 0 or max(width, height) / min(width, height) > 200:
        raise ValueError(f"a picture of {width} x {height} has no size Dust reads")
    w = max(MULTIPLE, round(width / MULTIPLE) * MULTIPLE)
    h = max(MULTIPLE, round(height / MULTIPLE) * MULTIPLE)
    if w * h > PIXELS:
        beta = math.sqrt(width * height / PIXELS)
        w = max(MULTIPLE, math.floor(width / beta / MULTIPLE) * MULTIPLE)
        h = max(MULTIPLE, math.floor(height / beta / MULTIPLE) * MULTIPLE)
    return w, h


def fit(picture: Any) -> Any:
    """A PIL picture (RGBA or RGB) on white, resized with Lanczos to `fit_size`."""
    from PIL import Image

    rgba = picture.convert("RGBA")
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    return rgb.resize(fit_size(*rgb.size), Image.Resampling.LANCZOS)


def temperature(attempt: int) -> float:
    """The temperature of an attempt (0 is the first): greedy, then 0.2, 0.4 and 0.6 for every later one."""
    return TEMPERATURES[min(max(int(attempt), 0), len(TEMPERATURES) - 1)]
