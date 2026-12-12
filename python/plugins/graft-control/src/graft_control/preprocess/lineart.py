"""Line art maps from the "informative drawings" generator (realistic or coarse weights, same layout).

The weights are a pickled state dict: read with `torch.load(weights_only=True)`; a file that needs code to load is
refused. White lines on black by default (`invert`), the convention of the lineart ControlNets.
"""

from __future__ import annotations

from pathlib import Path

import graft as lx
import numpy as np
import torch
from graft import In, Out

from graft_control.preprocess import common as c
from graft_control.preprocess.networks import LineartGenerator

TAG = "lineart"


def build(path: Path) -> torch.nn.Module:
    state = c.read_weights(path)
    if "model0.1.weight" not in state or "model4.1.weight" not in state:
        raise lx.UserError(f"{path.name} is not a lineart generator (expected model0.1 .. model4.1 tensors)")
    net = LineartGenerator(LineartGenerator.blocks_in(state))
    try:
        net.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise lx.ModelLoadError(f"{path.name} does not fit the lineart generator: {str(exc).splitlines()[0][:200]}") from exc
    return net.eval().requires_grad_(False)


def lineart_frames(net: torch.nn.Module, frames: np.ndarray, resolution: int, device: torch.device, invert: bool,
                   ctx: lx.Context) -> np.ndarray:
    def run(frame: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(frame.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
        line = net(x)[0, 0].float().cpu().numpy()  # dark lines on white
        return 1.0 - line if invert else line

    return c.per_frame(frames, resolution, run, multiple=4, ctx=ctx, activity="lineart")


@lx.node(
    id="Lineart",
    version="1.0",
    title="Line art",
    category="control/preprocessors",
    keywords=["LineArtPreprocessor", "lineart", "line art", "anime lineart"],
    description="Line art map for ControlNets from a line-art generator (realistic or coarse weights). White lines on black "
                "unless invert is off. Weights are read as plain tensors; a file that needs code to load is refused.",
    inputs=[
        c.image_input(),
        c.model_input("model", "Line-art generator weights (realistic or coarse)."),
        In("invert", "Bool", default=True, description="White lines on black (the ControlNet convention); off = dark lines on white."),
        c.resolution_input(),
        c.device_input(),
        lx.residency_input(),
    ],
    outputs=[Out("map", "Image")],
    device="gpu",
)
def lineart(ctx: lx.Context, *, image, model, invert, resolution, device, residency: str = "auto") -> dict:
    resolution = c.check_resolution(resolution)
    dev = c.torch_device(ctx, device)
    frames = c.frames_u8(image)
    entry = c.manager_entry(ctx, model, TAG, build, residency=residency)
    with ctx.models.use(entry, device=dev), torch.inference_mode():
        lines = lineart_frames(entry.module, frames, resolution, dev, bool(invert), ctx)
    return {"map": c.map_value(lines)}
