"""Driving-video preprocessing of Wan 2.2 Animate: Wan-Video/Wan2.2 `wan/modules/animate/preprocess/` (pose2d.py,
pose2d_utils.py, human_visualization.py, utils.py, process_pipepline.py; Apache-2.0), without OpenCV, ultralytics or the
SAM2 package:

- person detection with the release's YOLOv10m ONNX graph and whole-body keypoints (133 points) with its ViTPose-H ONNX
  graph, both through onnxruntime (heatmap decoding: the release's mmpose-derived "unbiased" DARK decoding, ported);
- the pose video: the release's 20-point body skeleton (ellipse limbs at 0.6 brightness, joints) and both hands, drawn
  with Pillow on black frames;
- the face video: per frame the 68 face keypoints' box widened by area 1.3 (more upwards), cropped and resized to 512 x 512;
- replacement mode: SAM2 video masks (transformers' Apache-2.0 `Sam2VideoModel`; the release's original-layout checkpoint
  keys renamed as transformers' `convert_sam2_video_to_hf.py` does, Apache-2.0) seeded on the body keypoints of key
  frames per 400-frame chunk, grown (7 x 7 dilation, 3 times) and filled per grid cell, and the background frames with
  the person cut out.

Numbers follow the release: detector 640 x 640, confidence 0.05, IoU 0.5, the largest person kept; the pose crop is
256 x 192 around the box widened 1.25 times; keypoint threshold 0.5 for drawing.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

DET_SIZE = 640
DET_CONF, DET_IOU, DET_SHAPE_RATIO = 0.05, 0.5, 0.4
POSE_RES = (256, 192)  # rows, cols
POSE_RESCALE = 1.25
FACE_SCALE, FACE_SIZE = 1.3, 512
THRESHOLD = 0.5
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])
SAM_CHUNK = 400
SAM_POINTS = [0, 1, 2, 5, 8, 11, 10, 13]  # nose, neck, shoulders, hips, knees of the 20-point body
CPU, CUDA = "CPUExecutionProvider", "CUDAExecutionProvider"


# -- onnxruntime -------------------------------------------------------------------------------------------------------

class OnnxModel(torch.nn.Module):
    """An onnxruntime session as a model-manager entry (no torch parameters; the provider is part of its key)."""

    def __init__(self, session: Any, provider: str):
        super().__init__()
        self.session, self.provider = session, provider

    def run(self, x: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.session.get_inputs()[0].name: x})[0]


def provider_for(choice: str) -> str:
    import onnxruntime as ort

    have = CUDA in ort.get_available_providers()
    if choice == "cpu" or (choice == "auto" and not have):
        return CPU
    if not have:
        raise ValueError("device is gpu but onnxruntime has no CUDA provider; use auto or cpu")
    return CUDA


def onnx_session(path: Path, provider: str) -> OnnxModel:
    """An ONNX graph; a graph with external tensor files (the release's ViTPose-H folder) is read from its own folder."""
    import onnxruntime as ort

    path = Path(path)
    if path.is_dir():
        path = path / "end2end.onnx"
    if path.suffix.lower() != ".onnx":
        raise ValueError(f"{path.name} is not an .onnx file")
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    session = ort.InferenceSession(str(path), sess_options=opts, providers=[provider] if provider == CPU else [provider, CPU])
    return OnnxModel(session, provider)


def _resize(img: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Bilinear (half-pixel centres, no antialiasing: OpenCV's INTER_LINEAR) of an `[H, W, C]` array, as float32."""
    t = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32)).permute(2, 0, 1)[None]
    return F.interpolate(t, size=(rows, cols), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()


# -- person detection (pose2d.py Yolo) ---------------------------------------------------------------------------------

def _nms(boxes_xywh: np.ndarray, scores: np.ndarray) -> list[int]:
    from torchvision.ops import nms

    if len(boxes_xywh) == 0:
        return []
    b = torch.from_numpy(boxes_xywh.astype(np.float32))
    xyxy = torch.cat([b[:, :2], b[:, :2] + b[:, 2:]], dim=1)
    s = torch.from_numpy(scores.astype(np.float32))
    keep = s >= DET_CONF
    idx = torch.nonzero(keep).flatten()
    kept = nms(xyxy[idx], s[idx], DET_IOU)
    return idx[kept].tolist()


def detect_person(det: OnnxModel, frame: np.ndarray) -> np.ndarray:
    """`frame [H, W, 3]` uint8 RGB -> `[x0, y0, x1, y1, score]` of the largest person (score -1: the whole frame)."""
    h, w = frame.shape[:2]
    x = (_resize(frame, DET_SIZE, DET_SIZE) / 255.0).transpose(2, 0, 1)[None].astype(np.float32)
    out = det.run(x)
    o = np.squeeze(out)
    if o.ndim == 1:
        o = o[None]
    if out.shape[-1] != 6 and out.shape[1] == 84:
        o = o.T
    xf, yf = w / DET_SIZE, h / DET_SIZE
    if o.shape[-1] == 6:
        keep = o[:, 4] >= DET_CONF
        scores, cls = o[keep, 4], o[keep, 5]
        b = o[keep, :4].copy()
        b[:, [0, 2]] *= xf
        b[:, [1, 3]] *= yf
        b[:, 2] -= b[:, 0]
        b[:, 3] -= b[:, 1]
        boxes = b.astype(np.int32)
    else:
        cs = o[:, 4:]
        best = cs.max(-1)
        keep = best >= DET_CONF
        cls, scores = cs[keep].argmax(-1), best[keep]
        xywh = o[keep, :4]
        boxes = np.concatenate([(xywh[:, 0:1] - xywh[:, 2:3] / 2) * xf, (xywh[:, 1:2] - xywh[:, 3:4] / 2) * yf, xywh[:, 2:3] * xf,
                                xywh[:, 3:4] * yf], axis=-1).astype(np.int32)
    rows = [[float(boxes[i][0]), float(boxes[i][1]), float(boxes[i][0] + boxes[i][2]), float(boxes[i][1] + boxes[i][3]),
             float(scores[i]), float(cls[i])] for i in _nms(boxes, scores)]
    people = [r for r in rows if int(r[5]) == 0 and r[4] > DET_CONF]
    if not people:
        return np.array([0.0, 0.0, float(w), float(h), -1.0])
    ref_shape = max(max(r[2] - r[0], r[3] - r[1]) for r in people)
    best_i, best_size = -1, h * w * -10.0
    for i, r in enumerate(people):
        size = (r[2] - r[0]) * (r[3] - r[1])
        shape = max(r[2] - r[0], r[3] - r[1])
        if size > best_size:
            if shape < ref_shape * DET_SHAPE_RATIO:
                continue
            best_i, best_size, ref_shape = i, size, shape
    if best_i < 0:
        return np.array([0.0, 0.0, float(w), float(h), -1.0])
    return np.array(people[best_i][:5])


# -- whole-body keypoints (pose2d.py ViTPose, pose2d_utils.py) ---------------------------------------------------------

def _transform(center: np.ndarray, scale: float, res: tuple[int, int]) -> np.ndarray:
    h = 200 * scale
    w = h / (res[0] / float(res[1]))
    t = np.zeros((3, 3))
    t[0, 0] = float(res[1]) / w
    t[1, 1] = float(res[0]) / h
    t[0, 2] = res[1] * (-float(center[0]) / w + 0.5)
    t[1, 2] = res[0] * (-float(center[1]) / h + 0.5)
    t[2, 2] = 1
    return t


def _point(pt: tuple[float, float], center: np.ndarray, scale: float, res: tuple[int, int]) -> np.ndarray:
    t = np.linalg.inv(_transform(center, scale, res))
    p = t @ np.array([pt[0] - 1, pt[1] - 1, 1.0])
    return np.array([round(p[0]), round(p[1])], dtype=int) + 1


def box_center_scale(box: np.ndarray, res: tuple[int, int] = POSE_RES, rescale: float = POSE_RESCALE) -> tuple[np.ndarray, np.ndarray]:
    aspect = res[0] / float(res[1])
    center = np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0])
    size = max((box[2] - box[0]) * aspect, box[3] - box[1])
    return center, np.array([size / aspect, size]) / 200.0 * rescale


def crop(img: np.ndarray, center: np.ndarray, scale: np.ndarray, res: tuple[int, int] = POSE_RES) -> np.ndarray:
    s = float(max(scale))
    ul = _point((1, 1), center, s, res) - 1
    br = _point((res[1] + 1, res[0] + 1), center, s, res) - 1
    out = np.zeros((br[1] - ul[1], br[0] - ul[0], img.shape[2]), dtype=np.float32)
    nx = max(0, -ul[0]), min(br[0], img.shape[1]) - ul[0]
    ny = max(0, -ul[1]), min(br[1], img.shape[0]) - ul[1]
    ox = max(0, ul[0]), min(img.shape[1], br[0])
    oy = max(0, ul[1]), min(img.shape[0], br[1])
    if nx[1] > nx[0] and ny[1] > ny[0]:
        out[ny[0]:ny[1], nx[0]:nx[1]] = img[oy[0]:oy[1], ox[0]:ox[1]]
    return _resize(out, res[0], res[1])


def _gauss(kernel: int) -> torch.Tensor:
    sigma = 0.3 * ((kernel - 1) * 0.5 - 1) + 0.8
    x = torch.arange(kernel, dtype=torch.float64) - (kernel - 1) / 2
    k = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    return (k[:, None] * k[None, :]).float()


def decode_heatmaps(heat: np.ndarray, center: np.ndarray, scale: np.ndarray, kernel: int = 11) -> np.ndarray:
    """`heat [K, H, W]` -> `[K, 3]` (x, y, score) in the frame: arg-max, then the DARK Taylor refinement on the log of the
    Gaussian-blurred heatmap (pose2d_utils.keypoints_from_heatmaps with unbiased=True, use_udp=False)."""
    k, h, w = heat.shape
    flat = heat.reshape(k, -1)
    idx = flat.argmax(1)
    maxv = flat.max(1)
    preds = np.stack([idx % w, idx // w], axis=1).astype(np.float64)
    preds[maxv <= 0] = -1
    t = torch.from_numpy(heat.astype(np.float32))[:, None]
    blur = F.conv2d(t, _gauss(kernel)[None, None], padding=kernel // 2)[:, 0]
    peak = t[:, 0].flatten(1).max(1).values
    bmax = blur.flatten(1).max(1).values
    blur = blur * torch.where(bmax != 0, peak / bmax, torch.zeros_like(bmax))[:, None, None]
    lg = np.log(np.maximum(blur.double().numpy(), 1e-10))
    for j in range(k):
        px, py = int(preds[j, 0]), int(preds[j, 1])
        if 1 < px < w - 2 and 1 < py < h - 2:
            hm = lg[j]
            dx = 0.5 * (hm[py][px + 1] - hm[py][px - 1])
            dy = 0.5 * (hm[py + 1][px] - hm[py - 1][px])
            dxx = 0.25 * (hm[py][px + 2] - 2 * hm[py][px] + hm[py][px - 2])
            dxy = 0.25 * (hm[py + 1][px + 1] - hm[py - 1][px + 1] - hm[py + 1][px - 1] + hm[py - 1][px - 1])
            dyy = 0.25 * (hm[py + 2][px] - 2 * hm[py][px] + hm[py - 2][px])
            if dxx * dyy - dxy ** 2 != 0:
                preds[j] += -np.linalg.inv(np.array([[dxx, dxy], [dxy, dyy]])) @ np.array([dx, dy])
    s = scale * 200.0
    out = np.empty((k, 3))
    out[:, 0] = preds[:, 0] * (s[0] / w) + center[0] - s[0] * 0.5
    out[:, 1] = preds[:, 1] * (s[1] / h) + center[1] - s[1] * 0.5
    out[:, 2] = maxv
    return out


def keypoints(pose: OnnxModel, frame: np.ndarray, box: np.ndarray | None) -> np.ndarray:
    """`[133, 3]` whole-body keypoints (COCO-WholeBody order) of one frame. The release feeds the crop channel-swapped
    (its frames pass a BGR conversion before the pose model), which is kept."""
    h, w = frame.shape[:2]
    if box is None or box[-1] <= 0 or (box[2] - box[0]) < 10 or (box[3] - box[1]) < 10:
        box = np.array([0, 0, w, h])
    center, scale = box_center_scale(box)
    img = crop(frame[..., ::-1].astype(np.float32), center, scale)
    x = ((img / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    heat = pose.run(x)[0]
    return decode_heatmaps(heat, center, scale)


_BODY_A = [0, 6, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3, 17, 20]
_BODY_B = [0, 5, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3, 18, 21]


@dataclass
class PoseMeta:
    """One frame's keypoints, normalised to 0..1 by the frame size, with the score as the third column."""

    width: int
    height: int
    body: np.ndarray  # [20, 3]
    lhand: np.ndarray  # [21, 3]
    rhand: np.ndarray  # [21, 3]
    face: np.ndarray  # [69, 3]


def metas(kp2ds: list[np.ndarray], width: int, height: int) -> list[PoseMeta]:
    out, last = [], None
    for kps in kp2ds:
        k = kps.copy()
        k[:, 0] /= width
        k[:, 1] /= height
        body = (k[_BODY_A] + k[_BODY_B]) / 2
        if body[:, :2].min(axis=1).max() < 0 and last is not None:
            body = last
        last = body
        out.append(PoseMeta(width, height, body, k[91:112].copy(), k[112:133].copy(), k[22:91].copy()))
    return out


# -- face crops (utils.get_face_bboxes) --------------------------------------------------------------------------------

def face_box(meta: PoseMeta, scale: float = FACE_SCALE) -> tuple[int, int, int, int] | None:
    h, w = meta.height, meta.width
    pts = meta.face[1:, :2] * (w, h)
    (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
    iw, ih = x1 - x0, y1 - y0
    if not (iw > 0 and ih > 0) or not np.isfinite([iw, ih]).all():
        return None
    area = iw * ih * scale
    nw, nh = math.sqrt(area * (iw / ih)), math.sqrt(area * (ih / iw))
    dw, dh = (nw - iw) / 2, (nh - ih) / 4
    return int(max(x0 - dw, 0)), int(min(x1 + dw, w)), int(max(y0 - 3 * dh, 0)), int(min(y1 + dh, h))


def face_crop(frame: np.ndarray, box: tuple[int, int, int, int] | None) -> np.ndarray:
    if box is not None:
        x0, x1, y0, y1 = box
        if x1 > x0 and y1 > y0:
            return _resize(frame[y0:y1, x0:x1], FACE_SIZE, FACE_SIZE)
    return _resize(frame, FACE_SIZE, FACE_SIZE)


# -- pose drawing (human_visualization.draw_aapose_new, draw_handpose_new) ---------------------------------------------

_LIMBS = [[2, 3], [2, 6], [3, 4], [4, 5], [6, 7], [7, 8], [2, 9], [9, 10], [10, 11], [2, 12], [12, 13], [13, 14], [2, 1], [1, 15],
          [15, 17], [1, 16], [16, 18], [14, 19], [11, 20]]
_COLORS = [[255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0], [0, 255, 0], [0, 255, 85],
           [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255], [170, 0, 255], [255, 0, 255],
           [255, 0, 170], [255, 0, 85], [200, 200, 0], [100, 100, 0]]
_HAND = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [0, 9], [9, 10], [10, 11], [11, 12], [0, 13], [13, 14],
         [14, 15], [15, 16], [0, 17], [17, 18], [18, 19], [19, 20]]


def _ellipse(cx: int, cy: int, a: int, b: int, angle: int) -> list[tuple[int, int]]:
    """OpenCV's ellipse2Poly at 1-degree steps."""
    ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    pts: list[tuple[int, int]] = []
    for d in range(0, 361):
        t = math.radians(d)
        x, y = a * math.cos(t), b * math.sin(t)
        p = (round(cx + x * ca - y * sa), round(cy + x * sa + y * ca))
        if not pts or p != pts[-1]:
            pts.append(p)
    return pts


def _hsv(h: float) -> tuple[int, int, int]:
    import colorsys

    r, g, b = colorsys.hsv_to_rgb(h, 1.0, 1.0)
    return int(round(r * 255)), int(round(g * 255)), int(round(b * 255))


def draw_pose(meta: PoseMeta, threshold: float = THRESHOLD) -> np.ndarray:
    """The release's pose frame: `[H, W, 3]` uint8 on black."""
    w, h = meta.width, meta.height
    img = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(img)
    stick = max(int(min(h, w) / 200) - 1, 1)
    body = meta.body.copy()
    body[:, 0] *= w
    body[:, 1] *= h
    for (i, j), color in zip(_LIMBS, _COLORS):
        k1, k2 = body[i - 1], body[j - 1]
        if k1[2] < threshold or k2[2] < threshold:
            continue
        mx, my = (k1[0] + k2[0]) / 2, (k1[1] + k2[1]) / 2
        length = math.hypot(k1[0] - k2[0], k1[1] - k2[1])
        angle = math.degrees(math.atan2(k1[1] - k2[1], k1[0] - k2[0]))
        d.polygon(_ellipse(int(mx), int(my), int(length / 2), stick, int(angle)), fill=tuple(int(c * 0.6) for c in color))
    for k, color in zip(body, _COLORS):
        if k[2] < threshold:
            continue
        x, y = int(k[0]), int(k[1])
        d.ellipse([x - stick, y - stick, x + stick, y + stick], fill=tuple(color))
    hs = max(max(int(min(h, w) / 200) - 1, 1) // 2, 1)
    for hand in (meta.lhand, meta.rhand):
        pts = hand.copy()
        pts[:, 0] *= w
        pts[:, 1] *= h
        for e, (i, j) in enumerate(_HAND):
            k1, k2 = pts[i], pts[j]
            if k1[2] < threshold or k2[2] < threshold:
                continue
            x1, y1, x2, y2 = int(k1[0]), int(k1[1]), int(k2[0]), int(k2[1])
            if x1 > 0.01 and y1 > 0.01 and x2 > 0.01 and y2 > 0.01:
                d.line([(x1, y1), (x2, y2)], fill=_hsv(e / len(_HAND)), width=hs)
        for k in pts:
            if k[2] < threshold:
                continue
            x, y = int(k[0]), int(k[1])
            if x > 0.01 and y > 0.01:
                d.ellipse([x - hs, y - hs, x + hs, y + hs], fill=(0, 0, 255))
    return np.asarray(img)


# -- SAM2 masks (process_pipepline.get_mask) ---------------------------------------------------------------------------

_SAM_KEYS = {
    "iou_prediction_head.layers.0": "iou_prediction_head.proj_in", "iou_prediction_head.layers.1": "iou_prediction_head.layers.0",
    "iou_prediction_head.layers.2": "iou_prediction_head.proj_out", "mask_decoder.output_upscaling.0": "mask_decoder.upscale_conv1",
    "mask_decoder.output_upscaling.1": "mask_decoder.upscale_layer_norm", "mask_decoder.output_upscaling.3": "mask_decoder.upscale_conv2",
    "mask_downscaling.0": "mask_embed.conv1", "mask_downscaling.1": "mask_embed.layer_norm1", "mask_downscaling.3": "mask_embed.conv2",
    "mask_downscaling.4": "mask_embed.layer_norm2", "mask_downscaling.6": "mask_embed.conv3", "dwconv": "depthwise_conv",
    "pwconv": "pointwise_conv", "fuser": "memory_fuser", "point_embeddings": "point_embed",
    "pe_layer.positional_encoding_gaussian_matrix": "shared_embedding.positional_embedding",
    "obj_ptr_tpos_proj": "temporal_positional_encoding_projection_layer", "no_obj_embed_spatial": "occlusion_spatial_embedding_parameter",
    "sam_prompt_encoder": "prompt_encoder", "sam_mask_decoder": "mask_decoder", "maskmem_tpos_enc": "memory_temporal_positional_encoding",
    "gamma": "scale", "image_encoder.neck": "vision_encoder.neck", "image_encoder": "vision_encoder.backbone", "neck.0": "neck.conv1",
    "neck.1": "neck.layer_norm1", "neck.2": "neck.conv2", "neck.3": "neck.layer_norm2", "pix_feat_proj": "feature_projection",
    "patch_embed.proj": "patch_embed.projection", "no_mem_embed": "no_memory_embedding", "no_mem_pos_enc": "no_memory_positional_encoding",
    "obj_ptr": "object_pointer", ".norm": ".layer_norm", "trunk.": "", "out_proj": "o_proj",
}
_THREE = {0: "proj_in", 1: "layers.0", 2: "proj_out"}


def sam_keys(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Original SAM2 checkpoint names -> transformers' Sam2VideoModel names (convert_sam2_video_to_hf.replace_keys)."""
    out = {}
    for key, value in state.items():
        for a, b in _SAM_KEYS.items():
            if a in key:
                key = key.replace(a, b)
        if m := re.match(r"vision_encoder.backbone.blocks.(\d+).mlp.layers.(\d+).*", key):
            key = key.replace(f"layers.{m.group(2)}", "proj_in" if m.group(2) == "0" else "proj_out")
        if m := re.match(r"mask_decoder.transformer.layers.(\d+).mlp.layers.(\d+).*", key):
            key = key.replace(f"mlp.layers.{m.group(2)}", "mlp.proj_in" if m.group(2) == "0" else "mlp.proj_out")
        if m := re.match(r"mask_decoder.pred_obj_score_head.layers.(\d+).*", key):
            key = key.replace(f"layers.{m.group(1)}", _THREE[int(m.group(1))])
        if m := re.match(r".*.output_hypernetworks_mlps.(\d+).layers.(\d+).*", key):
            key = key.replace(f"layers.{m.group(2)}", _THREE[int(m.group(2))])
        if re.match(r"vision_encoder.neck.convs.(\d+).conv", key):
            key = key.replace(".conv.", ".")
        if re.match(r"memory_encoder.o_proj.*", key):
            key = key.replace(".o_proj.", ".projection.")
        if m := re.match(r"object_pointer_proj.layers.(\d+).*", key):
            key = key.replace(f"layers.{m.group(1)}", _THREE[int(m.group(1))])
        if m := re.match(r"memory_encoder.mask_downsampler.encoder.(\d+).*", key):
            n = int(m.group(1))
            if n == 12:
                key = key.replace(f"encoder.{n}", "final_conv")
            elif n % 3 == 0:
                key = key.replace(f"encoder.{n}", f"layers.{n // 3}.conv")
            elif n % 3 == 1:
                key = key.replace(f"encoder.{n}", f"layers.{n // 3}.layer_norm")
        out[key] = value
    out["shared_image_embedding.positional_embedding"] = out["prompt_encoder.shared_embedding.positional_embedding"]
    out["prompt_encoder.point_embed.weight"] = torch.cat([out.pop(f"prompt_encoder.point_embed.{i}.weight") for i in range(4)], dim=0)
    return out


_HIERA = {  # patch width, blocks -> (backbone config, channel list); tiny is the transformers default
    (96, 12): ({}, None),
    (96, 16): ({"blocks_per_stage": [1, 2, 11, 2], "global_attention_blocks": [7, 10, 13]}, None),
    (112, 24): ({"hidden_size": 112, "embed_dim_per_stage": [112, 224, 448, 896], "num_attention_heads_per_stage": [2, 4, 8, 16],
                 "blocks_per_stage": [2, 3, 16, 3], "global_attention_blocks": [12, 16, 20],
                 "window_positional_embedding_background_size": [14, 14]}, [896, 448, 224, 112]),
    (144, 48): ({"hidden_size": 144, "embed_dim_per_stage": [144, 288, 576, 1152], "num_attention_heads_per_stage": [2, 4, 8, 16],
                 "blocks_per_stage": [2, 6, 36, 4], "global_attention_blocks": [23, 33, 43],
                 "window_positional_embedding_background_size": [7, 7], "window_size_per_stage": [8, 4, 16, 8]}, [1152, 576, 288, 144]),
}


def sam_config(state: dict[str, torch.Tensor], overrides: dict[str, Any] | None = None) -> Any:
    from transformers import Sam2HieraDetConfig, Sam2VideoConfig, Sam2VideoMaskDecoderConfig, Sam2VideoPromptEncoderConfig, Sam2VisionConfig

    width = int(state["vision_encoder.backbone.patch_embed.projection.weight"].shape[0])
    blocks = len({k.split(".")[3] for k in state if k.startswith("vision_encoder.backbone.blocks.")})
    if (width, blocks) not in _HIERA:
        raise ValueError(f"not a SAM2 Hiera tiny/small/base+/large checkpoint (patch width {width}, {blocks} blocks)")
    backbone, channels = _HIERA[(width, blocks)]
    vision = Sam2VisionConfig(backbone_config=Sam2HieraDetConfig(**backbone), **({"backbone_channel_list": channels} if channels else {}))
    v21 = "occlusion_spatial_embedding_parameter" in state
    return Sam2VideoConfig(vision_config=vision, prompt_encoder_config=Sam2VideoPromptEncoderConfig(),
                           mask_decoder_config=Sam2VideoMaskDecoderConfig(), enable_temporal_pos_encoding_for_object_pointers=v21,
                           enable_occlusion_spatial_embedding=v21, **(overrides or {}))


def read_sam(path: Path) -> dict[str, torch.Tensor]:
    """A SAM2 checkpoint: the original `.pt` (read weights-only) or a safetensors file, original or transformers names."""
    path = Path(path)
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path))
    else:
        blob = torch.load(path, map_location="cpu", weights_only=True)
        state = blob.get("model", blob) if isinstance(blob, dict) else blob
    if not isinstance(state, dict) or not state:
        raise ValueError(f"{path.name} holds no SAM2 weights")
    return state if any(k.startswith("vision_encoder.") for k in state) else sam_keys(state)


def build_sam(state: dict[str, torch.Tensor], overrides: dict[str, Any] | None = None) -> torch.nn.Module:
    from transformers import Sam2VideoModel

    model = Sam2VideoModel(sam_config(state, overrides))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError(f"SAM2 weights do not fit: {len(missing)} missing (e.g. {missing[:3]}), {len(unexpected)} unexpected "
                         f"(e.g. {unexpected[:3]})")
    return model.eval()


def sam_processor() -> Any:
    from transformers import Sam2ImageProcessor, Sam2VideoProcessor, Sam2VideoVideoProcessor

    return Sam2VideoProcessor(image_processor=Sam2ImageProcessor(), video_processor=Sam2VideoVideoProcessor())


def key_frames(n: int) -> list[int]:
    if n <= 0:
        return []
    count = 4 if n > 4 else 1
    return list(range(0, n, n // count))


def track_masks(model: Any, frames: np.ndarray, poses: list[PoseMeta], device: torch.device,
                check: Callable[[], None] = lambda: None) -> np.ndarray:
    """`frames [N, H, W, 3]` uint8 -> `[N, H, W]` uint8 0/1 person masks: per 400-frame chunk, SAM2 seeded with positive
    clicks on eight body keypoints of each key frame, propagated forward."""
    proc = sam_processor()
    n, h, w = frames.shape[:3]
    chunks = 1 if n < SAM_CHUNK else (n + SAM_CHUNK) // SAM_CHUNK
    out: list[np.ndarray] = []
    dtype = next(model.parameters()).dtype
    for c in range(chunks):
        part = frames[c * SAM_CHUNK:(c + 1) * SAM_CHUNK]
        kps = poses[c * SAM_CHUNK:(c + 1) * SAM_CHUNK]
        if len(part) == 0:
            continue
        session = proc.init_video_session(video=list(part), inference_device=device, video_storage_device="cpu", dtype=dtype)
        for k in key_frames(len(kps)):
            pts = (kps[k].body[SAM_POINTS, :2] * np.array([[w, h]])).astype(np.int32)
            proc.add_inputs_to_inference_session(session, frame_idx=k, obj_ids=1, input_points=[[pts.astype(float).tolist()]],
                                                 input_labels=[[[1] * len(pts)]])
            with torch.inference_mode():
                model(inference_session=session, frame_idx=k)
        masks: dict[int, np.ndarray] = {}
        with torch.inference_mode():
            for res in model.propagate_in_video_iterator(session):
                check()
                m = proc.post_process_masks([res.pred_masks], original_sizes=[[h, w]], binarize=False)[0]
                masks[int(res.frame_idx)] = (m[0, 0] > 0.0).to(torch.uint8).cpu().numpy()
        out.extend(masks.get(i, np.zeros((h, w), np.uint8)) for i in range(len(part)))
    return np.stack(out)


def grow(mask: np.ndarray, k: int = 7, iterations: int = 3) -> np.ndarray:
    """OpenCV's dilate with a k x k box, `iterations` times."""
    if iterations <= 0:
        return mask
    t = torch.from_numpy(mask.astype(np.float32))[None, None]
    for _ in range(iterations):
        t = F.max_pool2d(t, k, stride=1, padding=k // 2)
    return t[0, 0].to(torch.uint8).numpy()


def grid_fill(mask: np.ndarray, w_len: int = 1, h_len: int = 1) -> np.ndarray:
    """utils.get_aug_mask: every cell of a w_len x h_len grid over the mask's box that touches the mask is filled."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return mask
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    ws, hs = int((x1 - x0) / w_len), int((y1 - y0) / h_len)
    if ws <= 0 or hs <= 0:
        return mask
    out = mask.copy()
    for xa in range(x0, x1, ws):
        xb = min(xa + ws, x1)
        for ya in range(y0, y1, hs):
            yb = min(ya + hs, y1)
            if out[ya:yb, xa:xb].sum() > 0:
                out[ya:yb, xa:xb] = 1
    return out
