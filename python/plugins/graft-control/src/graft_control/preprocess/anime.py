"""Anime line art: the Anime2Sketch U-Net (MIT) turns an illustration into clean line work, white on black.

The generator is an eight-level pix2pix U-Net with instance normalisation, one grey channel out. It runs at a
multiple of 256 on each side (the network needs that), so the working size is rounded to the nearest 256.
Weights are the published `netG` state dict (pickle or safetensors, `module.` prefixes accepted).
"""

from __future__ import annotations

from pathlib import Path

import graft as g
import numpy as np
import torch
from graft import In, Out
from torch import nn

from graft_core.toolkit.weights import read_state_dict
from graft_control.preprocess import common as c

TAG = "lineart_anime"
MULTIPLE = 256


class _Skip(nn.Module):
    def __init__(self, outer: int, inner: int, cin: int | None = None, sub: nn.Module | None = None, *, outermost: bool = False,
                 innermost: bool = False):
        super().__init__()
        self.outermost = outermost
        norm = lambda ch: nn.InstanceNorm2d(ch, affine=False, track_running_stats=False)  # noqa: E731
        down = nn.Conv2d(cin or outer, inner, 4, 2, 1)
        if outermost:
            layers = [down, sub, nn.ReLU(True), nn.ConvTranspose2d(inner * 2, outer, 4, 2, 1), nn.Tanh()]
        elif innermost:
            layers = [nn.LeakyReLU(0.2, True), down, nn.ReLU(True), nn.ConvTranspose2d(inner, outer, 4, 2, 1), norm(outer)]
        else:
            layers = [nn.LeakyReLU(0.2, True), down, norm(inner), sub, nn.ReLU(True),
                      nn.ConvTranspose2d(inner * 2, outer, 4, 2, 1), norm(outer)]
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x) if self.outermost else torch.cat([x, self.model(x)], 1)


class UnetGenerator(nn.Module):
    """`[B, 3, H, W]` RGB in -1..1 (H, W multiples of 2**downs) -> `[B, 1, H, W]` in -1..1, dark lines on white."""

    def __init__(self, cin: int = 3, cout: int = 1, downs: int = 8, ngf: int = 64):
        super().__init__()
        block = _Skip(ngf * 8, ngf * 8, innermost=True)
        for _ in range(downs - 5):
            block = _Skip(ngf * 8, ngf * 8, sub=block)
        block = _Skip(ngf * 4, ngf * 8, sub=block)
        block = _Skip(ngf * 2, ngf * 4, sub=block)
        block = _Skip(ngf, ngf * 2, sub=block)
        self.model = _Skip(cout, ngf, cin, block, outermost=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def build(path: Path) -> torch.nn.Module:
    state = read_state_dict(path)
    if "model.model.0.weight" not in state:
        raise g.UserError(f"{path.name} is not an Anime2Sketch generator (expected model.model.* tensors)")
    net = UnetGenerator()
    try:
        net.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise g.ModelLoadError(f"{path.name} does not fit the Anime2Sketch generator: {str(exc).splitlines()[0][:200]}") from exc
    return net.eval().requires_grad_(False)


def anime_lines(net: torch.nn.Module, frames: np.ndarray, resolution: int, device: torch.device, invert: bool,
                ctx: g.Context) -> np.ndarray:
    def run(frame: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(frame.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None].to(device)
        line = (net(x)[0, 0].float().cpu().numpy() * 0.5 + 0.5).clip(0.0, 1.0)  # dark lines on white
        return 1.0 - line if invert else line

    return c.per_frame(frames, resolution, run, multiple=MULTIPLE, ctx=ctx, activity="lineart anime")


@g.node(
    id="LineartAnime",
    version="1.0",
    title="Line art (anime)",
    category="control/preprocessors",
    keywords=["LineartStandardPreprocessor", "AnimeLineArtPreprocessor", "lineart anime", "anime", "anime2sketch", "illustration"],
    description="Clean line art from an illustration or anime picture for line-art ControlNets, white lines on black unless "
                "invert is off. Uses the Anime2Sketch generator; the weights are a safetensors file or a pickle that holds only weights.",
    inputs=[
        c.image_input(),
        c.model_input("model", "Anime2Sketch generator weights.", "lineart_anime"),
        In("invert", "Bool", default=True, description="White lines on black (the ControlNet convention); off = dark lines on white."),
        c.resolution_input(),
        c.device_input(),
        g.residency_input(),
    ],
    outputs=[Out("map", "Image")],
    device="gpu", models=["model"],
)
def lineart_anime(ctx: g.Context, *, image, model, invert: bool = True, resolution: int = 1024, device: str = "auto",
                  residency: str = "auto") -> dict:
    resolution = c.check_resolution(resolution)
    dev = c.torch_device(ctx, device)
    frames = c.frames_u8(image)
    entry = c.manager_entry(ctx, model, TAG, build, residency=residency)
    with ctx.models.use(entry, device=dev), torch.inference_mode():
        lines = anime_lines(entry.module, frames, resolution, dev, bool(invert), ctx)
    return {"map": c.map_value(lines)}
