"""Tile resampling: a down- and up-sampled (and optionally blurred) copy of the image for tile ControlNets."""

from __future__ import annotations

import cv2
import graft as lx
import numpy as np
from graft import In, Out

from graft_control.preprocess import common as c


def tile_frame(frame: np.ndarray, downscale: float, blur: float) -> np.ndarray:
    h, w = frame.shape[:2]
    out = frame
    if downscale > 1.0:
        sh, sw = max(1, round(h / downscale)), max(1, round(w / downscale))
        out = cv2.resize(cv2.resize(out, (sw, sh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)
    if blur > 0.0:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    return out


@lx.node(
    id="TileResample",
    version="1.0",
    title="Tile resample",
    category="control/preprocessors",
    keywords=["TilePreprocessor", "tile", "blur tile"],
    description="The control image of a tile ControlNet: the image scaled down by `downscale` and back up, then blurred by "
                "`blur` (sigma in pixels at the working resolution). With the defaults the map is the image itself. Runs on the CPU.",
    inputs=[
        c.image_input(),
        In("downscale", "Float", default=1.0, min=1.0, max=16.0, step=0.1, description="Shrink factor before scaling back up (1 = none)."),
        In("blur", "Float", default=0.0, min=0.0, max=64.0, step=0.1, description="Gaussian blur sigma in pixels."),
        c.resolution_input(),
        c.device_input("Tile resampling always runs on the CPU."),
    ],
    outputs=[Out("map", "Image")],
    device="cpu",
)
def tile_resample(ctx: lx.Context, *, image, downscale, blur, resolution, device) -> dict:
    resolution = c.check_resolution(resolution)
    if downscale < 1.0:
        raise lx.UserError(f"downscale must be at least 1, got {downscale}")
    if blur < 0.0:
        raise lx.UserError(f"blur must not be negative, got {blur}")
    if downscale == 1.0 and blur == 0.0:
        return {"map": c.rgb_map_value(c.frames_u8(image))}
    frames = c.frames_u8(image)
    out = []
    for frame in frames:
        ctx.check_cancelled()
        h, w = frame.shape[:2]
        nh, nw = c.work_size(h, w, resolution)
        out.append(c.resize(tile_frame(c.resize(frame, nh, nw), float(downscale), float(blur)), h, w))
    return {"map": c.rgb_map_value(np.stack(out))}
