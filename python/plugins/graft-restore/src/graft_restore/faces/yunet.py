"""Face detection with five landmarks on the YuNet ONNX graph (OpenCV Zoo, MIT), run by onnxruntime on the CPU.

The graph takes a BGR image in 0..255 (no normalisation) and returns, for each stride 8, 16 and 32, a class score, an
objectness score, four box values and ten landmark values per grid cell. Boxes are centre offsets in cells plus log sizes;
the score of a cell is sqrt(class * objectness). Landmark order: the eye on the image's left, the eye on its right, the nose
tip, the mouth corner on the image's left, the mouth corner on its right.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import graft as g
import numpy as np

STRIDES = (8, 16, 32)
SCORE_THRESHOLD = 0.6
NMS_THRESHOLD = 0.3
MAX_SIDE = 640

_LOCK = threading.Lock()
_SESSIONS: dict[tuple[str, int], object] = {}


@dataclass
class Face:
    box: np.ndarray  # [4] x1, y1, x2, y2 in image pixels
    score: float
    kps: np.ndarray  # [5, 2] image pixels

    @property
    def area(self) -> float:
        return float(max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1]))


def session(path: Path):
    """The CPU inference session of a YuNet file, kept for the life of the worker (the graph is 0.2 MB)."""
    import onnxruntime as ort

    if path.suffix.lower() != ".onnx":
        raise g.UserError(f"{path.name} is not an .onnx file")
    key = (str(path), path.stat().st_mtime_ns)
    with _LOCK:
        if key not in _SESSIONS:
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            try:
                _SESSIONS[key] = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
            except Exception as exc:  # noqa: BLE001 - onnxruntime raises several types for a damaged graph
                raise g.ModelLoadError(f"{path.name} cannot be read as an ONNX graph ({str(exc)[:160]})") from exc
        return _SESSIONS[key]


def _nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        iw = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        ih = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = iw * ih
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9)
        order = rest[iou <= threshold]
    return keep


def decode(outputs: dict[str, np.ndarray], height: int, width: int, *, threshold: float = SCORE_THRESHOLD) -> list[Face]:
    """The faces of a YuNet result for an input of `height` x `width` pixels (boxes and landmarks in that frame), best first."""
    boxes, scores, kps = [], [], []
    for stride in STRIDES:
        cls, obj = outputs[f"cls_{stride}"].reshape(-1), outputs[f"obj_{stride}"].reshape(-1)
        box, pts = outputs[f"bbox_{stride}"].reshape(-1, 4), outputs[f"kps_{stride}"].reshape(-1, 10)
        rows, cols = height // stride, width // stride
        ys, xs = np.divmod(np.arange(rows * cols), cols)
        score = np.sqrt(np.clip(cls, 0.0, 1.0) * np.clip(obj, 0.0, 1.0))
        keep = score >= threshold
        if not keep.any():
            continue
        xs, ys, box, pts, score = xs[keep], ys[keep], box[keep], pts[keep], score[keep]
        cx, cy = (xs + box[:, 0]) * stride, (ys + box[:, 1]) * stride
        w, h = np.exp(box[:, 2]) * stride, np.exp(box[:, 3]) * stride
        boxes.append(np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1))
        kps.append(np.stack([(pts[:, 0::2] + xs[:, None]) * stride, (pts[:, 1::2] + ys[:, None]) * stride], axis=2))
        scores.append(score)
    if not boxes:
        return []
    boxes, scores, kps = np.concatenate(boxes), np.concatenate(scores), np.concatenate(kps)
    return [Face(boxes[i].copy(), float(scores[i]), kps[i].copy()) for i in _nms(boxes, scores, NMS_THRESHOLD)]


def detect(sess, rgb: np.ndarray, *, threshold: float = SCORE_THRESHOLD) -> list[Face]:
    """`[H, W, 3]` uint8 RGB -> the faces found, in image pixels, best score first."""
    import cv2

    h, w = rgb.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w))
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
    spec = sess.get_inputs()[0]
    fixed_h, fixed_w = (spec.shape[2], spec.shape[3]) if len(spec.shape) == 4 else (None, None)
    ph = fixed_h if isinstance(fixed_h, int) else -(-nh // 32) * 32
    pw = fixed_w if isinstance(fixed_w, int) else -(-nw // 32) * 32
    if isinstance(fixed_h, int) and isinstance(fixed_w, int) and (nh > ph or nw > pw):
        s = min(ph / nh, pw / nw)
        nh, nw = max(1, int(nh * s)), max(1, int(nw * s))
        small = cv2.resize(small, (nw, nh), interpolation=cv2.INTER_AREA)
        scale *= s
    canvas = np.zeros((ph, pw, 3), np.float32)
    canvas[:nh, :nw] = small[..., ::-1]  # BGR
    names = [o.name for o in sess.get_outputs()]
    raw = sess.run(None, {spec.name: canvas.transpose(2, 0, 1)[None]})
    faces = decode(dict(zip(names, raw)), ph, pw, threshold=threshold)
    for f in faces:
        f.box /= scale
        f.kps /= scale
    return faces
