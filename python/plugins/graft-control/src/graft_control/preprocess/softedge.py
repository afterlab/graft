"""HED soft edges: the mean of the five side outputs passed through a sigmoid, white edges on black.

`safe` mode quantises the edge strength to a few levels and blurs it, which removes the faint high-frequency
detail that makes ControlNets copy noise (the reference preprocessor's safe step).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import graft as g
import numpy as np
import torch
import torch.nn.functional as F
from graft import In, Out

from graft_core.toolkit.weights import read_state_dict
from graft_control.preprocess import common as c
from graft_control.preprocess.networks import HedNet

TAG = "hed"
g.model_rule("annotator", subtype="hed", description="HED soft edges", tensors=[{"name": "norm"}, {"name": "block1.convs.0.weight"}, {"name": "block5.convs.0.weight"}])
SAFE_STEP = 2
SAFE_SIGMA = 1.5  # at a 1024 short side; scaled with the frame


def build(path: Path) -> torch.nn.Module:
    state = read_state_dict(path)
    if "norm" not in state or "block1.convs.0.weight" not in state:
        raise g.UserError(f"{path.name} is not a HED annotator (expected norm and block1..block5 tensors)")
    net = HedNet()
    try:
        net.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise g.ModelLoadError(f"{path.name} does not fit the HED network: {str(exc).splitlines()[0][:200]}") from exc
    return net.eval().requires_grad_(False)


def safe_step(edge: np.ndarray) -> np.ndarray:
    """Quantise 0..1 edge strength to the levels {0, 1/2, 1} (floor of strength * 3, over 2, clipped)."""
    return np.clip(np.floor(edge * (SAFE_STEP + 1)) / SAFE_STEP, 0.0, 1.0)


def hed_edge(net: torch.nn.Module, frame: np.ndarray, device: torch.device, safe: bool) -> np.ndarray:
    h, w = frame.shape[:2]
    x = torch.from_numpy(frame.astype(np.float32)).permute(2, 0, 1)[None].to(device)  # 0..255, RGB
    sides = [F.interpolate(s.float(), size=(h, w), mode="bilinear", align_corners=False) for s in net(x)]
    edge = torch.sigmoid(torch.stack(sides).mean(0))[0, 0].cpu().numpy()
    if safe:
        edge = safe_step(edge)
        sigma = max(0.5, SAFE_SIGMA * min(h, w) / 1024.0)
        edge = cv2.GaussianBlur(edge, (0, 0), sigma)
    return edge


@g.node(
    id="SoftEdge",
    version="1.0",
    title="Soft edges (HED)",
    category="control/preprocessors",
    keywords=["HEDPreprocessor", "hed", "pidinet", "soft edge"],
    description="HED soft edge map for ControlNets, white edges on black. Safe mode quantises and blurs the edges like the "
                "reference preprocessor. The weights are a safetensors file or a pickle that holds only weights.",
    inputs=[
        c.image_input(),
        c.model_input("model", "HED annotator weights.", "hed"),
        In("safe", "Bool", default=True, description="Quantise and blur the edges (fewer noisy fine edges)."),
        c.resolution_input(),
        c.device_input(),
        g.residency_input(),
    ],
    outputs=[Out("map", "Image")],
    device="gpu", models=["model"],
)
def soft_edge(ctx: g.Context, *, image, model, safe, resolution, device, residency: str = "auto") -> dict:
    resolution = c.check_resolution(resolution)
    dev = c.torch_device(ctx, device)
    frames = c.frames_u8(image)
    entry = c.manager_entry(ctx, model, TAG, build, residency=residency)
    with ctx.models.use(entry, device=dev), torch.inference_mode():
        edges = c.per_frame(frames, resolution, lambda f: hed_edge(entry.module, f, dev, bool(safe)), ctx=ctx, activity="hed")
    return {"map": c.map_value(edges)}
