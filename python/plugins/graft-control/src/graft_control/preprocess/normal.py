"""Normal maps from a depth map: Sobel slopes of the depth turned into a tangent-space normal image.

Depth is read the way the depth preprocessors write it (0..1, near = white), so the map behaves as a height field
that rises toward the viewer. The slope unit is the short side of the image: a depth that rises by `strength` over
that many pixels is a 45 degree surface. The slopes need more than 8 bits: one 8-bit level is a step, not a slope, and
draws a contour line. Float maps are used as they are; a map with only 8-bit levels (a saved PNG) is smoothed first,
each pixel staying within half a level of its value.

Colours: `controlnet` is what the normal-map ControlNets were trained on (red = facing left, green = up, blue = to the
viewer), `opengl` has red = right and green = up, `directx` red = right and green = down.
"""

from __future__ import annotations

import cv2
import graft as g
import numpy as np
from graft import In, Out

from graft_core.toolkit.images import rgb_of

from graft_control.preprocess import common as c

METHODS = ["sobel"]
CONVENTIONS = ["controlnet", "opengl", "directx"]
SMOOTH_SIGMA = 6.0  # at a 1024 short side, scaled with the frame: below about 4 the fine grain of a depth network shows as hatching
DEBAND_SIGMAS = (16.0, 8.0, 4.0, 2.0, 1.0)  # at a 1024 short side: wide steps first


def deband(depth: np.ndarray) -> np.ndarray:
    """A depth map of 8-bit levels with its steps turned back into ramps (within half a level); any other map unchanged."""
    if float(np.abs(depth * 255.0 - np.round(depth * 255.0)).max()) > 1e-3:
        return depth
    half, scale, d = 0.5 / 255.0, min(depth.shape) / 1024.0, depth
    for sigma in DEBAND_SIGMAS:
        for _ in range(4):
            d = np.clip(cv2.GaussianBlur(d, (0, 0), max(sigma * scale, 0.5)), depth - half, depth + half)
    return d


def normal_frame(depth: np.ndarray, strength: float, convention: str, smooth: float = SMOOTH_SIGMA) -> np.ndarray:
    """`[h, w]` float depth (near = high) -> `[h, w, 3]` float normals in -1..1 (z to the viewer; x and y by the convention)."""
    h, w = depth.shape
    d = depth.astype(np.float32)
    sigma = smooth * min(h, w) / 1024.0
    if sigma > 0.05:
        d = cv2.GaussianBlur(d, (0, 0), sigma)
    scale = strength * min(h, w) / 8.0  # the Sobel kernel sums to 8 per unit slope
    dx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE) * scale
    dy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE) * scale  # derivative toward image down
    n = np.stack([dx if convention == "controlnet" else -dx, -dy if convention == "directx" else dy, np.ones_like(dx)], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def normal_frames(frames: np.ndarray, strength: float, convention: str, resolution: int, smooth: float = SMOOTH_SIGMA) -> np.ndarray:
    """`[B, H, W]` float depth maps 0..1 -> `[B, H, W, 3]` uint8 normal maps."""
    out = []
    for frame in frames:
        h, w = frame.shape[:2]
        nh, nw = c.work_size(h, w, resolution)
        depth = c.resize(deband(frame.astype(np.float32)), nh, nw)
        n = normal_frame(depth, strength, convention, smooth)
        rgb = np.clip((n * 0.5 + 0.5) * 255.0, 0, 255).round().astype(np.uint8)
        out.append(c.resize(rgb, h, w))
    return np.stack(out)


@g.node(
    id="NormalMap",
    version="1.0",
    title="Normal map",
    category="control/preprocessors",
    keywords=["NormalMapPreprocessor", "normal", "normal map", "bae", "surface normals"],
    description="Normal map from a depth map (the output of a depth preprocessor, near = white): Sobel slopes of the depth "
                "drawn as colours, by default those the normal-map ControlNets read. Strength scales the relief. Runs on the CPU.",
    inputs=[
        In("depth", "Image", description="A depth map, near = white (Depth map or Depth map (Depth Anything 3) output)."),
        In("method", "String", default="sobel", choices=METHODS, description="How slopes are measured."),
        In("strength", "Float", default=1.0, min=-64.0, max=64.0, step=0.1,
           description="Relief: a depth change of 1 over this many short sides of the image is a 45 degree slope. Negative flips it."),
        In("convention", "String", default="controlnet", choices=CONVENTIONS,
           description="What the colours mean. controlnet: red = left, green = up, as the normal-map ControlNets were trained "
                       "(normalbae). opengl: red = right, green = up. directx: red = right, green = down."),
        In("smooth", "Float", default=SMOOTH_SIGMA, min=0.0, max=32.0, step=0.1, advanced=True,
           description="Blur sigma in pixels at a 1024 short side, applied to the depth first. Depth networks leave a fine grain "
                       "that a ControlNet reads as hatching; lower it for more relief detail."),
        c.resolution_input(),
    ],
    outputs=[Out("map", "Image")],
    device="cpu",
)
def normal_map(ctx: g.Context, *, depth, method: str = "sobel", strength: float = 1.0, convention: str = "controlnet",
               smooth: float = SMOOTH_SIGMA, resolution: int = 1024) -> dict:
    if method not in METHODS or convention not in CONVENTIONS:
        raise g.UserError(f"method must be one of {METHODS} and convention one of {CONVENTIONS}")
    resolution = c.check_resolution(resolution)
    frames = rgb_of(depth).detach().float().cpu().clamp(0.0, 1.0).mean(dim=-1).numpy()  # float: 8 bits would draw contour lines
    return {"map": c.rgb_map_value(normal_frames(frames, float(strength), convention, resolution, float(smooth)))}
