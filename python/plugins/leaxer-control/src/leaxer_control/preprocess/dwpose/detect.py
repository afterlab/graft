"""Person detector: a YOLOX-style ONNX model (640x640 input, `[1, 8400, 85]` output: box, objectness, 80 classes).

BGR 0..255 input, letterboxed with grey padding; person boxes after score threshold and non-maximum suppression.
"""

from __future__ import annotations

import cv2
import numpy as np

from leaxer_control.preprocess.dwpose.session import OnnxModel

SIZE = 640
STRIDES = (8, 16, 32)
PAD_VALUE = 114
SCORE_THRESHOLD = 0.3
NMS_THRESHOLD = 0.45
MAX_PEOPLE = 16


def _grid() -> tuple[np.ndarray, np.ndarray]:
    grids, strides = [], []
    for s in STRIDES:
        n = SIZE // s
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), s))
    return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)


def detect_people(model: OnnxModel, rgb: np.ndarray) -> np.ndarray:
    """`[H, W, 3]` uint8 RGB -> `[N, 4]` float xyxy person boxes in the image's pixels, best first."""
    h, w = rgb.shape[:2]
    ratio = min(SIZE / h, SIZE / w)
    resized = cv2.resize(rgb[:, :, ::-1], (max(1, int(w * ratio)), max(1, int(h * ratio))), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((SIZE, SIZE, 3), PAD_VALUE, dtype=np.float32)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    name = model.session.get_inputs()[0].name
    out = model.run({name: np.ascontiguousarray(canvas.transpose(2, 0, 1))[None]})[0][0]
    grid, stride = _grid()
    xy = (out[:, :2] + grid) * stride
    wh = np.exp(out[:, 2:4]) * stride
    person = out[:, 4] * out[:, 5]
    keep = person > SCORE_THRESHOLD
    if not keep.any():
        return np.zeros((0, 4), dtype=np.float32)
    boxes = np.concatenate((xy[keep] - wh[keep] / 2, xy[keep] + wh[keep] / 2), axis=1) / ratio
    scores = person[keep]
    xywh = np.stack((boxes[:, 0], boxes[:, 1], boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]), axis=1)
    picked = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), SCORE_THRESHOLD, NMS_THRESHOLD)
    picked = np.array(picked, dtype=int).reshape(-1)[:MAX_PEOPLE]
    boxes = boxes[picked]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return boxes.astype(np.float32)
