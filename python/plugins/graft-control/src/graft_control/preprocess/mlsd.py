"""M-LSD straight line maps: white line segments on black, the control image of the MLSD ControlNet.

The network (large, 512 input) finds line centres and endpoint displacements; centres are kept when they are a local
maximum, score at least `score_thr` and the segment is longer than `dist_thr` (in 512-input pixels), as in the
reference decoder. The frame is squeezed to 512x512 for the network and the segments are scaled back to the frame.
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
from graft_control.preprocess.edge_nets import MobileV2MLSDLarge

TAG = "mlsd"
g.model_rule("annotator", subtype="mlsd", description="M-LSD straight lines (large)", tensors=[{"name": "backbone.features.0.0*"}, {"name": "block23.conv3.weight"}])
SIZE = 512
TOP_K = 200


def build(path: Path) -> torch.nn.Module:
    state = read_state_dict(path)
    if not any(k.startswith("backbone.features.0.0") for k in state) or "block23.conv3.weight" not in state:
        raise g.UserError(f"{path.name} is not an M-LSD large annotator (expected backbone.features and block15..block23 tensors)")
    net = MobileV2MLSDLarge()
    try:
        net.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise g.ModelLoadError(f"{path.name} does not fit the M-LSD large network: {str(exc).splitlines()[0][:200]}") from exc
    return net.eval().requires_grad_(False)


def decode(out: torch.Tensor, score_thr: float, dist_thr: float) -> np.ndarray:
    """`[9, h, w]` network output -> `[N, 4]` segments (x0, y0, x1, y1) in output-grid pixels."""
    heat = torch.sigmoid(out[0])[None]
    keep = (F.max_pool2d(heat, 3, stride=1, padding=1) == heat).float()
    scores, idx = torch.topk((heat * keep).reshape(-1), min(TOP_K, heat.numel()))
    w = out.shape[2]
    ys, xs = torch.div(idx, w, rounding_mode="floor"), idx % w
    disp = out[1:5][:, ys, xs]  # [4, K]: dx0, dy0, dx1, dy1
    length = torch.hypot(disp[0] - disp[2], disp[1] - disp[3])
    ok = (scores > score_thr) & (length > dist_thr)
    xs, ys, disp = xs[ok].float(), ys[ok].float(), disp[:, ok]
    return torch.stack([xs + disp[0], ys + disp[1], xs + disp[2], ys + disp[3]], dim=1).cpu().numpy()


def mlsd_lines(net: torch.nn.Module, frame: np.ndarray, device: torch.device, score_thr: float, dist_thr: float,
               thickness: int = 1) -> np.ndarray:
    """One `[h, w, 3]` uint8 RGB frame -> `[h, w]` float, white segments on black."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    x = np.concatenate([small, np.full((SIZE, SIZE, 1), 255, np.uint8)], axis=-1).astype(np.float32) / 127.5 - 1.0
    out = net(torch.from_numpy(x).permute(2, 0, 1)[None].to(device))[0].float()
    segs = decode(out, score_thr, dist_thr) * (SIZE / out.shape[2])  # to 512 input pixels
    canvas = np.zeros((h, w), np.uint8)
    for x0, y0, x1, y1 in segs * np.array([w / SIZE, h / SIZE, w / SIZE, h / SIZE]):
        cv2.line(canvas, (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1))), 255, thickness)
    return canvas.astype(np.float32) / 255.0


@g.node(
    id="MLSD",
    version="1.0",
    title="Line segments (M-LSD)",
    category="control/preprocessors",
    keywords=["M-LSDPreprocessor", "mlsd", "m-lsd", "straight lines", "architecture"],
    description="Straight line segment map for the MLSD ControlNet (rooms, buildings, furniture): white lines on black, from the "
                "M-LSD large network. Raise score_thr or dist_thr to keep fewer, longer lines.",
    inputs=[
        c.image_input(),
        c.model_input("model", "M-LSD large annotator weights (mlsd_large_512_fp32).", "mlsd"),
        In("score_thr", "Float", default=0.1, min=0.01, max=0.9, step=0.01, description="Minimum line score."),
        In("dist_thr", "Float", default=20.0, min=0.01, max=400.0, step=0.5,
           description="Minimum segment length, in pixels of the network's 512x512 input."),
        c.resolution_input(512),
        c.device_input(),
        g.residency_input(),
    ],
    outputs=[Out("map", "Image")],
    device="gpu", models=["model"],
)
def mlsd(ctx: g.Context, *, image, model, score_thr: float = 0.1, dist_thr: float = 20.0, resolution: int = 512,
         device: str = "auto", residency: str = "auto") -> dict:
    resolution = c.check_resolution(resolution)
    dev = c.torch_device(ctx, device)
    frames = c.frames_u8(image)
    entry = c.manager_entry(ctx, model, TAG, build, residency=residency)
    with ctx.models.use(entry, device=dev), torch.inference_mode():
        lines = c.per_frame(frames, resolution, lambda f: mlsd_lines(entry.module, f, dev, float(score_thr), float(dist_thr)),
                            ctx=ctx, activity="mlsd")
    return {"map": c.map_value(lines)}
