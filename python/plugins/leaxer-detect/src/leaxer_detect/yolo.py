"""Ultralytics YOLO detection and instance segmentation from an already loaded network (no `YOLO(path)`, which
would unpickle the file again): letterbox, forward, non-maximum suppression, boxes and masks back in image pixels."""

from __future__ import annotations

from dataclasses import dataclass

import leaxer as lx
import torch
import torch.nn.functional as F

try:  # ultralytics 8.4 moved the NMS next to the other ops
    from ultralytics.utils.nms import non_max_suppression
except ImportError:  # pragma: no cover - 8.3
    from ultralytics.utils.ops import non_max_suppression  # type: ignore[no-redef]
from ultralytics.utils import ops

IMGSZ = 640
PAD_VALUE = 114.0 / 255.0


@dataclass
class Found:
    """Detections of one image in pixels: `boxes` `[N, 4]` xyxy, `scores` `[N]`, `classes` `[N]` int, and `masks`
    `[N, H, W]` bool for a segmentation network (None for a box detector)."""

    boxes: torch.Tensor
    scores: torch.Tensor
    classes: torch.Tensor
    masks: torch.Tensor | None


def checkpoint_network(checkpoint: object) -> torch.nn.Module:
    """The network of an ultralytics checkpoint (the EMA copy when present), in fp32 eval mode."""
    net = None
    if isinstance(checkpoint, dict):
        net = checkpoint.get("ema") or checkpoint.get("model")
    if not isinstance(net, torch.nn.Module) or not hasattr(net, "names") or not hasattr(net, "stride"):
        raise lx.ModelLoadError("the file is not an ultralytics detector checkpoint (no network with class names)")
    net = net.float().eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def is_segmentation(net: torch.nn.Module) -> bool:
    return type(net.model[-1]).__name__.startswith("Segment")


def letterbox(frame: torch.Tensor, stride: int) -> tuple[torch.Tensor, float, int, int]:
    """`frame` `[3, H, W]` 0..1 -> (`[1, 3, h, w]` padded to a multiple of the stride, scale, pad_left, pad_top)."""
    h, w = frame.shape[1:]
    r = min(IMGSZ / h, IMGSZ / w)
    nh, nw = max(1, round(h * r)), max(1, round(w * r))
    x = F.interpolate(frame[None], size=(nh, nw), mode="bilinear", align_corners=False, antialias=r < 1.0)
    ph, pw = (-nh) % stride, (-nw) % stride
    top, left = ph // 2, pw // 2
    x = F.pad(x, (left, pw - left, top, ph - top), value=PAD_VALUE)
    return x, r, left, top


@torch.inference_mode()
def detect(net: torch.nn.Module, frame: torch.Tensor, *, threshold: float, max_det: int, iou: float = 0.7,
           device: torch.device) -> Found:
    """Run one `[H, W, 3]` frame through the network; instances below `threshold` are dropped, at most `max_det` kept."""
    h, w = frame.shape[:2]
    x, _, _, _ = letterbox(frame.permute(2, 0, 1).to(device).float(), int(max(net.stride)))
    out = net(x)
    segm = is_segmentation(net)
    preds = out[0] if isinstance(out, (tuple, list)) else out
    protos = None
    if segm:  # 8.4 nests (predictions, protos) in the first element, 8.3 returns them as the pair
        preds, protos = preds if isinstance(preds, (tuple, list)) else (preds, out[1])
    nc = len(net.names)
    det = non_max_suppression(preds, threshold, iou, nc=nc, max_det=max(1, max_det))[0]
    if det.shape[0] == 0:
        empty = torch.zeros(0, 4)
        return Found(empty, torch.zeros(0), torch.zeros(0, dtype=torch.long), torch.zeros(0, h, w, dtype=torch.bool) if segm else None)
    masks = None
    if segm:
        low = ops.process_mask(protos[0], det[:, 6:], det[:, :4], x.shape[2:], upsample=True)
        masks = (ops.scale_masks(low[None].float(), (h, w))[0] > 0.5).cpu()
    boxes = ops.scale_boxes(x.shape[2:], det[:, :4].clone(), (h, w)).cpu()
    return Found(boxes, det[:, 4].cpu(), det[:, 5].long().cpu(), masks)


def box_masks(boxes: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Filled rectangles `[N, H, W]` bool for a box detector's per-instance masks."""
    ys = torch.arange(h)[None, :, None]
    xs = torch.arange(w)[None, None, :]
    x0, y0, x1, y1 = (boxes[:, i].round().long()[:, None, None] for i in range(4))
    return (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)


