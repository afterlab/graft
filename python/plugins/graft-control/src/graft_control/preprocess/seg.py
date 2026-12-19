"""Semantic segmentation maps in the ADE20K palette, the control image of segmentation ControlNets.

UperNet with a ConvNeXt backbone (`UperNetForSemanticSegmentation`, Apache-2.0) from a Hugging Face layout folder
(config.json beside the weights): every pixel gets the colour of its most likely ADE20K class.
Loading reads weights and a JSON config only (no remote code, no network).
"""

from __future__ import annotations

from pathlib import Path

import graft as g
import numpy as np
import torch
from graft import In, Out

from graft_control.preprocess import common as c
from graft_control.preprocess.seg_palette import ADE20K_PALETTE

TAG = "upernet"
MODELS = ["upernet_convnext_small"]
MULTIPLE = 32
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PALETTE = np.array(ADE20K_PALETTE, dtype=np.uint8)


def build(path: Path) -> torch.nn.Module:
    if not (path.parent / "config.json").is_file():
        raise g.UserError(f"{path.name}: config.json is missing next to the weights (Hugging Face layout expected)")
    from transformers import UperNetForSemanticSegmentation

    try:
        model = UperNetForSemanticSegmentation.from_pretrained(
            str(path.parent), use_safetensors=path.suffix.lower() == ".safetensors", local_files_only=True,
            trust_remote_code=False, torch_dtype=torch.float32)
    except (OSError, ValueError) as exc:
        raise g.ModelLoadError(f"{path.name} cannot be loaded as UperNet ({type(exc).__name__}: {str(exc)[:160]})") from exc
    if model.config.num_labels != len(PALETTE):
        raise g.UserError(f"{path.name} has {model.config.num_labels} classes; the ADE20K palette has {len(PALETTE)}")
    return model.eval().requires_grad_(False)


def classes_of(logits: torch.Tensor, height: int, width: int) -> np.ndarray:
    """`[1, C, h, w]` logits -> `[H, W]` class ids (bilinear upsampling before the argmax)."""
    up = torch.nn.functional.interpolate(logits.float(), size=(height, width), mode="bilinear", align_corners=False)
    return up[0].argmax(dim=0).cpu().numpy()


def segment_frames(model: torch.nn.Module, frames: np.ndarray, resolution: int, device: torch.device, ctx: g.Context) -> np.ndarray:
    """`[B, H, W, 3]` uint8 -> `[B, H, W, 3]` uint8 palette images."""
    out = []
    for i, frame in enumerate(frames):
        ctx.check_cancelled()
        ctx.progress(i, len(frames), "segmentation")
        h, w = frame.shape[:2]
        nh, nw = c.work_size(h, w, resolution, MULTIPLE)
        x = (c.resize(frame, nh, nw).astype(np.float32) / 255.0 - MEAN) / STD
        t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].to(device)
        out.append(PALETTE[classes_of(model(pixel_values=t).logits, h, w)])
    ctx.progress(len(frames), len(frames), "segmentation")
    return np.stack(out)


@g.node(
    id="Segmentation",
    version="1.0",
    title="Segmentation (ADE20K)",
    category="control/preprocessors",
    keywords=["UperNetSegPreprocessor", "seg", "segmentation", "ade20k", "semantic", "upernet"],
    description="Semantic segmentation map for segmentation ControlNets: each pixel drawn in the colour of its ADE20K class. "
                "Needs UperNet ConvNeXt weights in Hugging Face layout (config.json next to the weights).",
    inputs=[
        c.image_input(),
        In("model_type", "String", default=MODELS[0], choices=MODELS, description="The network family of the weights."),
        c.model_input("model", "UperNet ConvNeXt annotator (Hugging Face layout).", "upernet"),
        c.resolution_input(512),
        c.device_input(),
        g.residency_input(),
    ],
    outputs=[Out("map", "Image")],
    device="gpu", models=["model"],
)
def segmentation(ctx: g.Context, *, image, model, model_type: str = MODELS[0], resolution: int = 512, device: str = "auto",
                 residency: str = "auto") -> dict:
    resolution = c.check_resolution(resolution)
    if model_type not in MODELS:
        raise g.UserError(f"model_type must be one of {MODELS}, got {model_type!r}")
    dev = c.torch_device(ctx, device)
    frames = c.frames_u8(image)
    entry = c.manager_entry(ctx, model, TAG, build, residency=residency)
    with ctx.models.use(entry, device=dev), torch.inference_mode():
        maps = segment_frames(entry.module, frames, resolution, dev, ctx)
    return {"map": c.rgb_map_value(maps)}
