"""Harness file of splat training for `python -m graft_core_dev.check_family splat_training`.

A tiny random Depth Anything 3 multi-view checkpoint laid out as the release's `model.safetensors` (`model.` names, the ray branch's
shared norm stored once), 12 blocks of width 128, and eight frames of a ring of our own (coloured Gaussians seen from around them) as
RGBA PNGs beside it. `full` runs Load image sequence (the frames and their alpha as the mattes) -> Solve cameras -> Train splat -> camera rings -> Fine-tune splat on the rings -> camera guides; `seed2` the same
with another training seed, which gives another splat.
"""

from __future__ import annotations

from pathlib import Path

NAME = "splat_training"
PLUGIN = "python/plugins/graft-3d"
WITH = ("python/plugins/graft-control", "python/plugins/graft-media")
EXAMPLES = ["python/plugins/graft-3d/examples/splat-polish-from-rings.graft"]
MODEL_FOLDER = "annotators"
SIZE, FRAMES = 32, 8
# Every depth sample inside the mattes is a seed point (no confidence cut, no random subset): a cut or a subset would turn the
# roundings of another attention kernel into another set of points, and the attention check compares the chains' outputs.
SHAPES = {name: {"rings.ring_1": (2, 48, 32, 3), "rings.frames": (4, 48, 32, 3), "solve.frames": (FRAMES, SIZE, SIZE, 3),
                 "train.views": (1, 80, 96, 3)} for name in ("full", "seed2")}
DIFFERENT = [("full", "train.splat", "seed2", "train.splat")]
TINY = (128, 12, True, 4, (5, 7, 9, 11), 16, (8, 8, 16, 16))


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import math

    import torch
    from safetensors.torch import save_file

    from graft_control.preprocess import da3

    net = da3.DepthAnything3(da3.Config(*TINY), views=True)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if p.ndim == 1 and name.endswith("weight"):
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=gen))
            elif p.ndim == 1:
                p.copy_(0.05 * torch.randn(p.shape, generator=gen))
            else:
                p.copy_(torch.randn(p.shape, generator=gen) * (0.5 / math.sqrt(p[0].numel())))
    state = {f"model.{k}": v.detach().contiguous() for k, v in net.state_dict().items()}
    for level in (1, 2, 3):  # the release stores the shared norm of the ray branch once
        for part in ("weight", "bias"):
            state.pop(f"model.head.scratch.output_conv2_aux.{level}.2.{part}")
    root.mkdir(parents=True, exist_ok=True)
    path = root / "model.safetensors"
    save_file(state, str(path))
    _frames(root / "frames")
    return {"model": path}


def _frames(folder: Path) -> None:
    import math

    import numpy as np
    import torch
    from PIL import Image

    from graft_3d.splat import Splat
    from graft_3d.splat import rasterize as R

    gen = torch.Generator().manual_seed(0)
    n = 300
    means = torch.randn(n, 3, generator=gen) * torch.tensor([0.3, 0.45, 0.3])
    colours = torch.where(means[:, 1:2] > 0, torch.tensor([[0.9, 0.3, 0.2]]), torch.tensor([[0.2, 0.5, 0.9]]))
    splat = Splat(means, torch.full((n, 3), -2.6), torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1), torch.full((n,), 2.0), (colours - 0.5) / R.SH_C0)
    for i in range(FRAMES):
        a = 2 * math.pi * i / FRAMES
        eye = torch.tensor([3.0 * math.sin(a), -0.6, -3.0 * math.cos(a)])
        z = -eye / eye.norm()
        x = torch.linalg.cross(torch.tensor([0.0, -1.0, 0.0]), z)
        x = x / x.norm()
        rot = torch.stack([x, torch.linalg.cross(z, x), z])
        v = torch.eye(4)
        v[:3, :3], v[:3, 3] = rot, -rot @ eye
        img, alpha = R.render(splat, R.Camera(v, SIZE * 1.2, SIZE * 1.2, SIZE / 2, SIZE / 2, SIZE, SIZE), (0.5, 0.5, 0.5))
        rgba = torch.cat([img, alpha[..., None]], -1).clamp(0, 1)
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray((rgba * 255).round().to(torch.uint8).numpy(), "RGBA").save(folder / f"ring.{i + 1:04d}.png")


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    path = files["model"]
    model = {"path": str(path), "name": path.name, "kind": "annotator", "arch": "depth_anything_3"}

    pattern = str(path.parent / "frames" / "ring.####.png")

    def run(seed: int) -> list[dict]:
        return [
            {"id": "seq", "node": "LoadImageSequence", "inputs": {"pattern": pattern, "fps": 24.0}},
            {"id": "solve", "node": "SolveCamerasDA3", "inputs": {"frames": {"$from": "seq.images"}, "matte": {"$from": "seq.mask"}, "model": model, "max_frames": 170,
                                                                 "resolution": 56, "confidence": 0.0, "max_points": 5000000}},
            {"id": "train", "node": "TrainSplat", "inputs": {"cameras": {"$from": "solve.cameras"}, "frames": {"$from": "solve.frames"},
                                                             "mattes": {"$from": "solve.mattes"}, "steps": 20, "cap_max": 500, "seed": seed}},
            {"id": "rings", "node": "RenderSplatRings", "inputs": {"splat": {"$from": "train.splat"}, "cameras": {"$from": "train.cameras"},
                                                                   "width": 32, "height": 48, "ring_length": 2, "head_ring": True}},
            {"id": "polish", "node": "FinetuneSplat", "inputs": {"splat": {"$from": "train.splat"}, "cameras": {"$from": "rings.cameras"},
                                                                 "frames": {"$from": "rings.frames"}, "steps": 10, "cap_max": 600}},
            {"id": "guides", "node": "RenderSplatGuides", "inputs": {"splat": {"$from": "polish.splat"}, "cameras": {"$from": "train.cameras"},
                                                                     "length": 2, "mode": "depth_clay"}},
        ]

    return {"full": run(0), "seed2": run(1)}
