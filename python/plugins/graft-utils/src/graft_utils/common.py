"""Shared pieces: per-frame PIL mapping and the slider helper.

The ported image nodes work on 8-bit RGB through Pillow, one frame at a time, as the original nodes do; a batch is
processed frame by frame and keeps its size.
"""

from __future__ import annotations

from collections.abc import Callable

import graft as lx
import torch
from PIL import Image

from graft_core.image.tensors import pil_to_tensor, rgb_of, to_pil


def slider() -> dict:
    return lx.w.slider()


def map_frames(image: lx.ImageValue, fn: Callable[[Image.Image], Image.Image]) -> lx.ImageValue:
    """Run `fn` on every frame of the batch as an 8-bit RGB PIL image and stack the results."""
    out = []
    for frame in rgb_of(image):
        res = fn(to_pil(frame))
        out.append(pil_to_tensor(res if res.mode == "RGB" else res.convert("RGB")))
    if len({tuple(t.shape) for t in out}) != 1:
        raise lx.UserError("the frames of the batch came out in different sizes")
    return lx.ImageValue(torch.stack(out))
