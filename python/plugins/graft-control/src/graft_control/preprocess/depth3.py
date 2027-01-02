"""Depth Anything 3 depth maps: true depth from a DINOv2 backbone, written out as a control map.

The depth is inverted (or kept linear), normalised per image and drawn near = white like the Depth Anything V2
annotator, so every depth ControlNet and depth-aware node accepts it. The annotator is the single safetensors file of
the published checkpoints (`model.safetensors`); its size (small, base, large), head (depth and confidence, or depth
and sky) and layer layout are read from the tensors. Loading reads that file only: no remote code, no config, no
network. The camera and ray tensors of the multi-view variants are not used (single image in, depth out).
"""

from __future__ import annotations

from pathlib import Path

import graft as g
import numpy as np
import torch
from graft import In, Out

from graft_core.toolkit.weights import read_state_dict
from graft_control.preprocess import common as c
from graft_control.preprocess import da3

TAG = "depth_anything_3"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MAPPINGS = ["inverse", "linear"]
NORMALISE = ["percentile", "min-max"]
SKY_THRESHOLD = 0.3

# Registry badge of the published checkpoints (a plugin header rule), so a model slot finds the file.
g.model_rule("annotator", subtype="depth_anything_3", prefixes=["model."], description="Depth Anything 3 (DINOv2 backbone and DPT head)",
             tensors=[{"name": "backbone.pretrained.blocks.0.attn.qkv.weight"}, {"name": "head.projects.0.weight"}])


def build(path: Path) -> torch.nn.Module:
    if path.suffix.lower() != ".safetensors":
        raise g.UserError(f"{path.name}: the Depth Anything 3 annotator must be a model.safetensors file")
    raw = read_state_dict(path)
    names = da3.strip_prefix(raw)
    try:
        cfg = da3.infer_config({k: tuple(raw[v].shape) for k, v in names.items()})
    except ValueError as exc:
        raise g.UserError(f"{path.name}: {exc}") from exc
    with torch.device("meta"):
        net = da3.DepthAnything3(cfg)
    state = {k: raw[v] for k, v in names.items() if not da3.is_unused(k)}
    missing, unexpected = set(net.state_dict()) - set(state), set(state) - set(net.state_dict())
    if missing or unexpected:
        raise g.UserError(f"{path.name} does not match the Depth Anything 3 layout "
                          f"({len(missing)} tensors missing, {len(unexpected)} unexpected)")
    net.load_state_dict(state, assign=True)
    return net.float().eval().requires_grad_(False)


def to_map(depth: np.ndarray, mapping: str, normalise: str, near_white: bool, sky: np.ndarray | None) -> np.ndarray:
    """`[h, w]` true depth -> 0..1 control map. Sky pixels (mono variants) count as the farthest depth."""
    valid = np.ones(depth.shape, dtype=bool) if sky is None else sky < SKY_THRESHOLD
    if valid.sum() < 16:
        valid = np.ones(depth.shape, dtype=bool)
    v = 1.0 / np.maximum(depth, 1e-6) if mapping == "inverse" else depth
    lo, hi = (np.percentile(v[valid], (1, 99)) if normalise == "percentile" else (v[valid].min(), v[valid].max()))
    out = np.clip((v - lo) / (hi - lo), 0.0, 1.0) if hi - lo > 1e-12 else np.zeros_like(v)
    # inverse depth is large when near, linear depth is large when far
    if (mapping == "linear") == near_white:
        out = 1.0 - out
    if sky is not None:
        out = np.where(valid, out, 0.0 if near_white else 1.0)
    return out.astype(np.float32)


def depth_frames(model: torch.nn.Module, frames: np.ndarray, resolution: int, device: torch.device, ctx: g.Context,
                 mapping: str, normalise: str, near_white: bool) -> tuple[np.ndarray, np.ndarray]:
    """`[B, H, W, 3]` uint8 -> (`[B, H, W]` control maps, `[B, H, W]` confidence 0..1) as float32."""
    maps, confs = [], []
    for i, frame in enumerate(frames):
        ctx.check_cancelled()
        ctx.progress(i, len(frames), "depth")
        h, w = frame.shape[:2]
        nh, nw = c.work_size(h, w, resolution, da3.PATCH)
        x = (c.resize(frame, nh, nw).astype(np.float32) / 255.0 - MEAN) / STD
        t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].to(device)
        out = model(t)
        grow = lambda a: torch.nn.functional.interpolate(a[:, None].float(), size=(h, w), mode="bicubic", align_corners=False)[0, 0].cpu().numpy()  # noqa: E731
        depth = np.maximum(grow(out["depth"]), 1e-6)
        sky = grow(out["sky"]) if "sky" in out else None
        maps.append(to_map(depth, mapping, normalise, near_white, sky))
        if "confidence" in out:
            conf = np.log(np.maximum(grow(out["confidence"]), 1.0))  # confidence is 1 + exp(logit)
            top = float(np.percentile(conf, 99))
            confs.append(np.clip(conf / top, 0.0, 1.0) if top > 1e-9 else np.zeros_like(conf))
        else:
            confs.append(np.ones((h, w), dtype=np.float32))
    ctx.progress(len(frames), len(frames), "depth")
    return np.stack(maps), np.stack(confs).astype(np.float32)


@g.node(
    id="DepthMapDA3",
    version="1.1",
    title="Depth map (Depth Anything 3)",
    category="control/preprocessors",
    keywords=["Depth Anything 3", "DA3", "depth anything", "depth", "ray depth", "metric depth", "DepthAnythingV3"],
    description="Depth Anything 3 depth map for ControlNets and depth-aware nodes: true depth turned into a map normalised "
                "to 0..1 per image (near = white by default), plus a confidence map. Takes the model.safetensors of "
                "DA3-SMALL, DA3-LARGE or DA3MONO-LARGE; sky in the mono variants is drawn as the farthest depth. For DA3-LARGE-1.1 the "
                "model card names Apache-2.0 and the authors' GitHub table CC BY-NC 4.0: commercial use is not settled.",
    inputs=[
        c.image_input(),
        c.model_input("model", "Depth Anything 3 annotator (model.safetensors).", "depth_anything_3"),
        c.resolution_input(),
        In("mapping", "String", default="inverse", choices=MAPPINGS, advanced=True,
           description="inverse maps 1/depth like the ControlNet depth annotators; linear maps the depth itself."),
        In("normalize", "String", default="percentile", choices=NORMALISE, advanced=True,
           description="percentile ignores the extreme 1% at each end; min-max stretches the full range.", was=["normalise"]),
        In("near_white", "Bool", default=True, description="Near is white (the ControlNet convention); off draws near as black."),
        c.device_input(),
        g.residency_input(),
    ],
    outputs=[Out("map", "Image"), Out("confidence", "Image")],
    device="gpu", models=["model"],
)
def depth_map_da3(ctx: g.Context, *, image, model, resolution, mapping: str = "inverse", normalize: str = "percentile",
                  near_white: bool = True, device: str = "auto", residency: str = "auto") -> dict:
    resolution = c.check_resolution(resolution)
    if mapping not in MAPPINGS or normalize not in NORMALISE:
        raise g.UserError(f"mapping must be one of {MAPPINGS} and normalize one of {NORMALISE}")
    dev = c.torch_device(ctx, device)
    frames = c.frames_u8(image)
    entry = c.manager_entry(ctx, model, TAG, build, residency=residency)
    with ctx.models.use(entry, device=dev), torch.inference_mode():
        maps, conf = depth_frames(entry.module, frames, resolution, dev, ctx, mapping, normalize, near_white)
    return {"map": c.map_value(maps), "confidence": c.map_value(conf)}
