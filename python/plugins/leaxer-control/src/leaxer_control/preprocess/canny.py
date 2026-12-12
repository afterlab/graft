"""Canny edges with OpenCV on 8-bit luminance: white edges on black, same size and batch as the input.

`resolution` is the short side the detector runs at (0 = the input size); the map is resized back to the
input size, so thresholds behave the same for any input and the map lines up with the source frame.
OpenCV runs on the CPU whatever `device` says (the port exists on every preprocessor).
"""

from __future__ import annotations

import cv2
import leaxer as lx
import numpy as np
import torch
from leaxer import In, Out

DEVICES = ["auto", "gpu", "cpu"]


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


def canny_map(image: torch.Tensor, low: int = 100, high: int = 200, resolution: int = 1024) -> torch.Tensor:
    """`[B, H, W, 3]` float 0..1 -> `[B, H, W, 3]` float edge map (white on black)."""
    if not (0 <= low <= 255 and 0 <= high <= 255):
        raise lx.UserError(f"low and high must be within 0..255, got {low} and {high}")
    if low > high:
        raise lx.UserError(f"low ({low}) must not exceed high ({high})")
    if resolution < 0 or resolution > 16384:
        raise lx.UserError(f"resolution must be within 0..16384, got {resolution}")
    frames = (image[..., :3].detach().float().cpu().clamp(0, 1) * 255.0).round().to(torch.uint8).numpy()
    out = np.stack([_edges(np.ascontiguousarray(f), int(low), int(high), int(resolution)) for f in frames])
    edges = torch.from_numpy(out).float().div_(255.0)
    return edges.unsqueeze(-1).expand(*edges.shape, 3).contiguous()


@lx.node(
    id="Canny",
    version="1.0",
    title="Canny edges",
    category="control/preprocess",
    description="Canny edge map for ControlNets: white edges on black, same size as the input. Resolution is the short "
                "side the detector runs at (0 = input size); the map is resized back to the input size. Runs on the CPU.",
    inputs=[
        In("image", "Image"),
        In("low", "Int", default=100, min=0, max=255, description="Lower hysteresis threshold."),
        In("high", "Int", default=200, min=0, max=255, description="Upper hysteresis threshold."),
        In("resolution", "Int", default=1024, min=0, max=16384, step=8, description="Short side the detector runs at; 0 = input size."),
        In("device", "String", default="auto", choices=DEVICES, advanced=True, description="Canny always runs on the CPU."),
    ],
    outputs=[Out("map", "Image")],
    device="cpu",
)
def canny(ctx: lx.Context, *, image, low, high, resolution, device) -> dict:
    t = image.tensor if isinstance(image, lx.ImageValue) else image
    if t.ndim == 3:
        t = t.unsqueeze(0)
    return {"map": lx.ImageValue(canny_map(t, low, high, resolution))}
