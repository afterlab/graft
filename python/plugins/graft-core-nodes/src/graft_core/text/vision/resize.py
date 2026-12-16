"""Picture rules of the VL recipes (what a recipe's render applies before the processor's own patch-grid resize):

- `area(image, target, multiple)`: the aspect kept, the area near `target` and both sides rounded to `multiple`
  (Qwen-Image Edit-Plus reads its condition pictures at `384 * 384`; `EDIT_PLUS_AREA`), Lanczos.
- `h3_canvas`, `stretch`, `cover`: MiniMax-H3's canvas (short edge 768, area at most 768 * 1344, multiple 32;
  aspect 1:4 to 4:1), the first keyframe stretched onto it and every other one cover-cropped with H3's own rounding.
- `on_white(image)`: RGBA composited over white (Qwen-Image 2.1 trains its vision input that way; the VAE keeps alpha).
- `h3_video_frames(frames, fps, sample_fps, temporal_patch)`: the frames MiniMax-H3's conditioner reads of a reference
  video and the timestamp of each merged pair.

Rules follow the diffusers pipelines of the releases (Apache-2.0): `pipeline_qwenimage_edit_plus.calculate_dimensions`,
`pipeline_qwenimage21` and `modular_pipelines/minimax_h3` (`resolve_canvas_size`, `MiniMaxH3ResizeStep`,
`_sample_video_condition_frames`).
"""

from __future__ import annotations

import math
from typing import Any

from graft_core.text.vision.processing import to_pil

EDIT_PLUS_AREA = 384 * 384
H3_SHORT_EDGE, H3_MAX_PIXELS, H3_MULTIPLE = 768, 768 * 1344, 32


def area_size(width: int, height: int, target: int = EDIT_PLUS_AREA, multiple: int = 32) -> tuple[int, int]:
    """(width, height) with the aspect of `width x height`, about `target` pixels, sides rounded to `multiple`."""
    ratio = width / height
    w = math.sqrt(target * ratio)
    h = w / ratio
    return round(w / multiple) * multiple, round(h / multiple) * multiple


def area(image: Any, target: int = EDIT_PLUS_AREA, multiple: int = 32) -> Any:
    pic = to_pil(image)
    w, h = area_size(*pic.size, target=target, multiple=multiple)
    return stretch(pic, w, h)


def stretch(image: Any, width: int, height: int) -> Any:
    """Resized to exactly `width x height` (Lanczos), aspect not kept."""
    from PIL import Image

    pic = to_pil(image)
    return pic if pic.size == (width, height) else pic.resize((width, height), Image.Resampling.LANCZOS)


def cover(image: Any, width: int, height: int) -> Any:
    """Scaled to cover `width x height` and centre-cropped (sizes rounded, offsets `(src - dst) // 2`)."""
    from PIL import Image

    pic = to_pil(image)
    if pic.size == (width, height):
        return pic
    scale = max(width / pic.size[0], height / pic.size[1])
    size = (max(width, round(pic.size[0] * scale)), max(height, round(pic.size[1] * scale)))
    left, top = max(0, (size[0] - width) // 2), max(0, (size[1] - height) // 2)
    return pic.resize(size, Image.Resampling.LANCZOS).crop((left, top, left + width, top + height))


def h3_canvas(aspect_width: float, aspect_height: float, *, multiple: int = H3_MULTIPLE, short_edge: int = H3_SHORT_EDGE,
              max_pixels: int = H3_MAX_PIXELS) -> tuple[int, int]:
    """MiniMax-H3's canvas `(height, width)` for an aspect (or a keyframe's size)."""
    if aspect_width <= 0 or aspect_height <= 0:
        raise ValueError(f"the aspect ratio must be positive, got {aspect_width}:{aspect_height}")
    ratio = aspect_width / aspect_height
    if not 0.25 <= ratio <= 4.0:
        raise ValueError(f"MiniMax-H3 takes aspect ratios from 1:4 to 4:1, got {aspect_width}:{aspect_height}")
    width, height = (short_edge * ratio, float(short_edge)) if ratio >= 1.0 else (float(short_edge), short_edge / ratio)
    if width * height > max_pixels:
        scale = (max_pixels / (width * height)) ** 0.5
        width, height = width * scale, height * scale
    return max(multiple, round(height / multiple) * multiple), max(multiple, round(width / multiple) * multiple)


def h3_keyframes(images: list[Any], height: int | None = None, width: int | None = None) -> tuple[list[Any], int, int]:
    """Keyframes on MiniMax-H3's canvas: the canvas from the first keyframe unless given, the first stretched, the
    others cover-cropped. The release always takes the canvas from the first keyframe, so its stretch only rounds the
    sides to whole cells; on a given canvas of another shape (more than 10% off) the first is cover-cropped too, or the
    clip would open on a squashed picture. Returns (pictures, height, width)."""
    pics = [to_pil(i) for i in images]
    if (height is None) != (width is None):
        raise ValueError("height and width go together, or neither")
    if height is None:
        height, width = h3_canvas(*pics[0].size)
    aspect = (pics[0].width * height) / (pics[0].height * width)
    rounding = 1 / 1.1 <= aspect <= 1.1
    return [stretch(p, width, height) if i == 0 and rounding else cover(p, width, height) for i, p in enumerate(pics)], height, width


def on_white(image: Any) -> Any:
    """An RGBA picture composited over white (others unchanged)."""
    from PIL import Image

    pic = to_pil(image)
    if pic.mode != "RGBA":
        return pic
    white = Image.new("RGB", pic.size, (255, 255, 255))
    white.paste(pic, mask=pic.getchannel("A"))
    return white


def h3_video_frames(frames: Any, fps: float, sample_fps: float = 2.0, temporal_patch: int = 2) -> tuple[list[Any], list[float]]:
    """MiniMax-H3's read of a reference video: every `fps / sample_fps`-th frame (deduplicated), and one timestamp per
    merged group of `temporal_patch` frames (the mean of the group; the last frame repeats to fill a group)."""
    n = len(frames)
    stride = fps / sample_fps
    indices: list[int] = []
    cursor = 0.0
    while round(cursor) < n:
        if not indices or round(cursor) > indices[-1]:
            indices.append(round(cursor))
        cursor += stride
    if len(indices) < temporal_patch:
        minimum = round((temporal_patch - 1) * stride) + 1
        raise ValueError(f"a reference video read at {sample_fps:g} fps needs at least {minimum} frames at {fps:g} fps, got {n}")
    stamps = [i / sample_fps for i in range(len(indices))]
    stamps += [stamps[-1]] * (-len(stamps) % temporal_patch)
    blocks = [(stamps[i] + stamps[i + temporal_patch - 1]) / 2 for i in range(0, len(stamps), temporal_patch)]
    return [frames[i] for i in indices], blocks
