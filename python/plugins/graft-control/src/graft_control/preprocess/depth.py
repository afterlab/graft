"""Depth Anything V2 depth maps: relative inverse depth, normalised per image, near = white.

The annotator is a Hugging Face layout folder (`config.json` + `model.safetensors`); the node's file input points
at the weights file. Loading reads safetensors and a JSON config only (no remote code, no network).
"""

from __future__ import annotations

from pathlib import Path

import graft as g
import numpy as np
import torch
from graft import Out

from graft_control.preprocess import common as c
from graft_core.toolkit.weights import read_header

TAG = "depth_anything_v2"
MULTIPLE = 14
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def build(path: Path) -> torch.nn.Module:
    if path.suffix.lower() != ".safetensors":
        raise g.UserError(f"{path.name}: the depth annotator must be a Hugging Face layout folder with model.safetensors")
    if not (path.parent / "config.json").is_file():
        raise g.UserError(f"{path.name}: config.json is missing next to the weights (Hugging Face layout expected)")
    header, _ = read_header(path)
    if not any(k.startswith("backbone.embeddings.patch_embeddings") for k in header):
        raise g.UserError(f"{path.name} is not a Depth Anything V2 file in Hugging Face layout (the original layout is not supported)")
    from transformers import DepthAnythingForDepthEstimation

    model = DepthAnythingForDepthEstimation.from_pretrained(str(path.parent), use_safetensors=True, local_files_only=True,
                                                            trust_remote_code=False, torch_dtype=torch.float32)
    return model.eval().requires_grad_(False)


def normalise(depth: np.ndarray) -> np.ndarray:
    lo, hi = float(depth.min()), float(depth.max())
    return (depth - lo) / (hi - lo) if hi - lo > 1e-12 else np.zeros_like(depth)


def depth_frames(model: torch.nn.Module, frames: np.ndarray, resolution: int, device: torch.device, ctx: g.Context) -> np.ndarray:
    """`[B, H, W, 3]` uint8 -> `[B, H, W]` float 0..1 (near = 1)."""
    out = []
    for i, frame in enumerate(frames):
        ctx.check_cancelled()
        ctx.progress(i, len(frames), "depth")
        h, w = frame.shape[:2]
        nh, nw = c.work_size(h, w, resolution, MULTIPLE)
        x = (c.resize(frame, nh, nw).astype(np.float32) / 255.0 - MEAN) / STD
        t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].to(device)
        d = model(pixel_values=t).predicted_depth[:, None].float()
        d = torch.nn.functional.interpolate(d, size=(h, w), mode="bicubic", align_corners=False)[0, 0]
        out.append(normalise(d.cpu().numpy()))
    ctx.progress(len(frames), len(frames), "depth")
    return np.stack(out)


@g.node(
    id="DepthMap",
    version="1.0",
    title="Depth map (Depth Anything V2)",
    category="control/preprocessors",
    keywords=["DepthAnythingPreprocessor", "depth anything", "depth", "midas", "zoe"],
    description="Depth Anything V2 depth map for ControlNets: relative inverse depth normalised to 0..1 per image, near = white. "
                "Needs the annotator in Hugging Face layout (config.json next to model.safetensors).",
    inputs=[
        c.image_input(),
        c.model_input("model", "Depth Anything V2 annotator (Hugging Face layout).", "depth_anything_v2"),
        c.resolution_input(),
        c.device_input(),
        g.residency_input(),
    ],
    outputs=[Out("map", "Image")],
    device="gpu", models=["model"],
)
def depth_map(ctx: g.Context, *, image, model, resolution, device, residency: str = "auto") -> dict:
    resolution = c.check_resolution(resolution)
    dev = c.torch_device(ctx, device)
    frames = c.frames_u8(image)
    entry = c.manager_entry(ctx, model, TAG, build, residency=residency)
    with ctx.models.use(entry, device=dev), torch.inference_mode():
        depth = depth_frames(entry.module, frames, resolution, dev, ctx)
    return {"map": c.map_value(depth)}
