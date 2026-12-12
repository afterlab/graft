"""Canny edges with OpenCV on 8-bit luminance: white edges on black, same size and batch as the input.

`resolution` is the short side the detector runs at (0 = the input size); the map is resized back to the
input size, so thresholds behave the same for any input and the map lines up with the source frame.
OpenCV runs on the CPU whatever `device` says (the port exists on every preprocessor).
"""

from __future__ import annotations

import cv2
import graft as lx
import numpy as np
from graft import In, Out

from graft_control.preprocess import common as c


def _edges(frame: np.ndarray, low: int, high: int, resolution: int) -> np.ndarray:
    """One `[H, W, 3]` uint8 RGB frame -> `[H, W]` uint8 edges."""
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    if resolution <= 0 or resolution == min(h, w):
        return cv2.Canny(gray, low, high)
    s = resolution / min(h, w)
    size = (max(1, round(w * s)), max(1, round(h * s)))
    small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    edges = cv2.Canny(small, low, high)
    return cv2.resize(edges, (w, h), interpolation=cv2.INTER_AREA if s > 1 else cv2.INTER_LINEAR)


def canny_map(frames: np.ndarray, low: int, high: int, resolution: int) -> np.ndarray:
    """`[B, H, W, 3]` uint8 RGB -> `[B, H, W]` float edges (white = edge)."""
    if not (0 <= low <= 255 and 0 <= high <= 255):
        raise lx.UserError(f"low and high must be within 0..255, got {low} and {high}")
    if low > high:
        raise lx.UserError(f"low ({low}) must not exceed high ({high})")
    return np.stack([_edges(np.ascontiguousarray(f), int(low), int(high), resolution) for f in frames]).astype(np.float32) / 255.0


@lx.node(
    id="Canny",
    version="1.0",
    title="Canny edges",
    category="control/preprocessors",
    keywords=["CannyEdgePreprocessor", "canny", "edges"],
    description="Canny edge map for ControlNets: white edges on black, same size as the input. Resolution is the short "
                "side the detector runs at (0 = input size); the map is resized back to the input size. Runs on the CPU.",
    inputs=[
        c.image_input(),
        In("low", "Int", default=100, min=0, max=255, description="Lower hysteresis threshold."),
        In("high", "Int", default=200, min=0, max=255, description="Upper hysteresis threshold."),
        c.resolution_input(),
        c.device_input("Canny always runs on the CPU."),
    ],
    outputs=[Out("map", "Image")],
    device="cpu",
)
def canny(ctx: lx.Context, *, image, low, high, resolution, device) -> dict:
    resolution = c.check_resolution(resolution)
    if device == "gpu":
        ctx.log.info("Canny runs on the CPU (OpenCV); the device setting is ignored")
    return {"map": c.map_value(canny_map(c.frames_u8(image), low, high, resolution))}
