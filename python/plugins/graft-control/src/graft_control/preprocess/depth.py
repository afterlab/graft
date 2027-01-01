"""Depth Anything V2 depth maps: relative inverse depth, normalised per image, near = white.

The annotator is a safetensors file in Hugging Face layout; the node's file input points at it. A `config.json` beside it is
read; without one (the declared download is the one file) the network's sizes come from the tensors. Loading reads safetensors
and JSON only (no remote code, no network).
"""

from __future__ import annotations

from pathlib import Path

import graft as g
import numpy as np
import torch
from graft import Out
from safetensors.torch import load_file

from graft_control.preprocess import common as c
from graft_core.toolkit.weights import read_header

TAG = "depth_anything_v2"
MULTIPLE = 14
STAGES = {12: [3, 6, 9, 12], 24: [5, 12, 18, 24]}  # the backbone's layers (12: small and base, 24: large) -> the ones the head reads
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def config_of(shapes: dict[str, tuple[int, ...]]):
    """The release's configuration of a relative depth network with these tensors, or None for one of another shape."""
    from transformers import DepthAnythingConfig, Dinov2Config

    layers = 1 + max((int(k.split(".")[3]) for k in shapes if k.startswith("backbone.encoder.layer.")), default=-1)
    neck = [shapes.get(f"neck.reassemble_stage.layers.{i}.projection.weight") for i in range(4)]
    fusion, head = shapes.get("neck.convs.0.weight"), shapes.get("head.conv2.weight")
    if layers not in STAGES or None in (*neck, fusion, head):
        return None
    hidden = shapes["backbone.embeddings.patch_embeddings.projection.weight"][0]
    side = round((shapes["backbone.embeddings.position_embeddings"][1] - 1) ** 0.5) * MULTIPLE
    backbone = Dinov2Config(hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=max(1, hidden // 64), image_size=side,
                            patch_size=MULTIPLE, out_indices=STAGES[layers], apply_layernorm=True, reshape_hidden_states=False)
    return DepthAnythingConfig(backbone_config=backbone, patch_size=MULTIPLE, reassemble_hidden_size=hidden,
                               neck_hidden_sizes=[n[0] for n in neck], fusion_hidden_size=fusion[0], head_hidden_size=head[0])


def build(path: Path) -> torch.nn.Module:
    if path.suffix.lower() != ".safetensors":
        raise g.UserError(f"{path.name}: the depth annotator must be a safetensors file in Hugging Face layout")
    header, _ = read_header(path)
    if not any(k.startswith("backbone.embeddings.patch_embeddings") for k in header):
        raise g.UserError(f"{path.name} is not a Depth Anything V2 file in Hugging Face layout (the original layout is not supported)")
    from transformers import DepthAnythingForDepthEstimation

    if path.name == "model.safetensors" and (path.parent / "config.json").is_file():
        model = DepthAnythingForDepthEstimation.from_pretrained(str(path.parent), use_safetensors=True, local_files_only=True,
                                                                trust_remote_code=False, torch_dtype=torch.float32)
        return model.eval().requires_grad_(False)
    config = None if "metric" in path.name.lower() else config_of({k: tuple(v.shape) for k, v in header.items()})
    if config is None:
        raise g.UserError(f"{path.name}: put the config.json of this network beside it, with the weights named model.safetensors")
    model = DepthAnythingForDepthEstimation.from_pretrained(None, config=config, state_dict=load_file(str(path)), torch_dtype=torch.float32)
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
                "Takes the annotator in Hugging Face layout.",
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
