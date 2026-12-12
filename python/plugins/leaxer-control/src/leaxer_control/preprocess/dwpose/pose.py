"""Whole-body pose model: an RTMPose-style SimCC ONNX model (288x384 crop in, 133 keypoints out as two 1-D
classifications). Returns keypoints in the image's pixels with a confidence per keypoint."""

from __future__ import annotations

import cv2
import numpy as np

from leaxer_control.preprocess.dwpose.session import OnnxModel

INPUT_W, INPUT_H = 288, 384
PADDING = 1.25
SIMCC_SPLIT = 2.0
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def _crop(rgb: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """The padded box grown to the model's aspect, warped to the input size: (input, (x0, y0, width, height) of the region)."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    bw, bh = (box[2] - box[0]) * PADDING, (box[3] - box[1]) * PADDING
    aspect = INPUT_W / INPUT_H
    if bw > bh * aspect:
        bh = bw / aspect
    else:
        bw = bh * aspect
    x0, y0 = cx - bw / 2, cy - bh / 2
    sx, sy = INPUT_W / bw, INPUT_H / bh
    m = np.array([[sx, 0, -x0 * sx], [0, sy, -y0 * sy]], dtype=np.float32)
    crop = cv2.warpAffine(rgb, m, (INPUT_W, INPUT_H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    return crop, (x0, y0, bw, bh)


def estimate(model: OnnxModel, rgb: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`[H, W, 3]` uint8 RGB and `[N, 4]` boxes -> keypoints `[N, 133, 2]` and scores `[N, 133]`."""
    name = model.session.get_inputs()[0].name
    kps, scores = [], []
    for box in boxes:
        crop, (x0, y0, bw, bh) = _crop(rgb, box)
        x = ((crop.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None]
        sx, sy = model.run({name: np.ascontiguousarray(x)})[:2]
        sx, sy = sx[0], sy[0]
        lx_, ly_ = sx.argmax(-1), sy.argmax(-1)
        score = np.minimum(sx.max(-1), sy.max(-1))
        loc = np.stack((lx_, ly_), -1).astype(np.float32) / SIMCC_SPLIT
        loc = loc / np.array([INPUT_W, INPUT_H], dtype=np.float32) * np.array([bw, bh], dtype=np.float32) + np.array([x0, y0], dtype=np.float32)
        loc[score <= 0] = -1
        kps.append(loc)
        scores.append(score)
    if not kps:
        return np.zeros((0, 133, 2), dtype=np.float32), np.zeros((0, 133), dtype=np.float32)
    return np.stack(kps), np.stack(scores)
