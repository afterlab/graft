"""Face detection, alignment and recognition on ONNX models (the antelopev2 set: SCRFD-10G with keypoints, ArcFace R100).

SCRFD (detector): the image is scaled to fit `size` x `size` (aspect kept, top-left, zero padding), normalised as
`(x - 127.5) / 128` in RGB, and the three strides (8, 16, 32; two anchors per cell) give scores, box distances and five
keypoint offsets per anchor. Boxes above the score threshold go through non-maximum suppression (IoU 0.4).

ArcFace (recognizer): the face is warped to 112 x 112 by the similarity transform (Umeyama, with scale) that takes its
five keypoints to the ArcFace template, normalised as `(x - 127.5) / 127.5` in RGB, and the network gives a 512-wide
embedding. The raw embedding is what the identity adapters take; the similarity score uses the normalised one.

Keypoint order everywhere: left eye, right eye, nose, left mouth corner, right mouth corner (image left/right).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import graft as g
import numpy as np

from graft_control.preprocess.dwpose.session import OnnxModel

DET_SIZE = 640
DET_THRESHOLD = 0.5
NMS_THRESHOLD = 0.4
STRIDES = (8, 16, 32)
ANCHORS = 2
ARCFACE_SIZE = 112
ARCFACE_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
                            dtype=np.float32)


@dataclass
class Face:
    box: np.ndarray  # [4] xyxy, image pixels
    score: float
    kps: np.ndarray  # [5, 2] image pixels
    embedding: np.ndarray | None = None  # [512] raw ArcFace output

    @property
    def area(self) -> float:
        return float(max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1]))

    def normed(self) -> np.ndarray:
        if self.embedding is None:
            raise ValueError("face has no embedding")
        return self.embedding / max(float(np.linalg.norm(self.embedding)), 1e-12)


def _nms(dets: np.ndarray, threshold: float) -> list[int]:
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1, yy1 = np.maximum(x1[i], x1[order[1:]]), np.maximum(y1[i], y1[order[1:]])
        xx2, yy2 = np.minimum(x2[i], x2[order[1:]]), np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(iou <= threshold)[0] + 1]
    return keep


def _centers(height: int, width: int, stride: int) -> np.ndarray:
    xy = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
    xy = (xy * stride).reshape(-1, 2)
    return np.stack([xy] * ANCHORS, axis=1).reshape(-1, 2) if ANCHORS > 1 else xy


def detect(model: OnnxModel, rgb: np.ndarray, *, size: int = DET_SIZE, threshold: float = DET_THRESHOLD) -> list[Face]:
    """`[H, W, 3]` uint8 RGB -> the faces found, best score first."""
    h, w = rgb.shape[:2]
    if h / w > 1.0:
        nh, nw = size, max(1, int(size / (h / w)))
    else:
        nw, nh = size, max(1, int(size * (h / w)))
    scale = nh / h
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[:nh, :nw] = cv2.resize(rgb, (nw, nh))
    blob = ((canvas.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]
    name = model.session.get_inputs()[0].name
    outs = model.run({name: np.ascontiguousarray(blob)})
    if len(outs) != 9:
        raise g.UserError(f"face detector: expected an SCRFD model with keypoints (9 outputs), this one has {len(outs)}")
    outs = [o[0] if o.ndim == 3 else o for o in outs]
    scores, boxes, kpss = [], [], []
    for i, stride in enumerate(STRIDES):
        s, d, k = outs[i][:, 0], outs[i + 3] * stride, outs[i + 6] * stride
        c = _centers(size // stride, size // stride, stride)
        keep = np.where(s >= threshold)[0]
        if keep.size == 0:
            continue
        c, d, k = c[keep], d[keep], k[keep]
        boxes.append(np.stack([c[:, 0] - d[:, 0], c[:, 1] - d[:, 1], c[:, 0] + d[:, 2], c[:, 1] + d[:, 3]], axis=-1))
        kpss.append(np.stack([c[:, j % 2] + k[:, j] for j in range(10)], axis=-1).reshape(-1, 5, 2))
        scores.append(s[keep])
    if not scores:
        return []
    score = np.concatenate(scores)
    order = score.argsort()[::-1]
    box = (np.concatenate(boxes) / scale)[order]
    kps = (np.concatenate(kpss) / scale)[order]
    dets = np.hstack([box, score[order, None]]).astype(np.float32)
    return [Face(box=dets[i, :4], score=float(dets[i, 4]), kps=kps[i].astype(np.float32)) for i in _nms(dets, NMS_THRESHOLD)]


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The 2x3 similarity (rotation, uniform scale, translation) that maps `src` points onto `dst` in the least-squares
    sense (Umeyama 1991, with scaling)."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    a = d.T @ s / src.shape[0]
    sign = np.ones(2)
    if np.linalg.det(a) < 0:
        sign[-1] = -1
    u, sv, vt = np.linalg.svd(a)
    rank = np.linalg.matrix_rank(a)
    if rank == 0:
        raise g.UserError("face keypoints are degenerate (all in one point)")
    if rank == 1 and np.linalg.det(u) * np.linalg.det(vt) > 0:
        r = u @ vt
    elif rank == 1:
        flip = sign.copy()
        flip[-1] = -1
        r = u @ np.diag(flip) @ vt
    else:
        r = u @ np.diag(sign) @ vt
    scale = float(sv @ sign) / s.var(0).sum()
    t = mu_d - scale * (r @ mu_s)
    return np.hstack([scale * r, t[:, None]]).astype(np.float32)


def arcface_crop(rgb: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """The 112 x 112 ArcFace crop of a face (zero border)."""
    m = similarity_transform(kps, ARCFACE_TEMPLATE)
    return cv2.warpAffine(rgb, m, (ARCFACE_SIZE, ARCFACE_SIZE), borderValue=0.0)


def embed(model: OnnxModel, rgb: np.ndarray, face: Face) -> np.ndarray:
    """The raw ArcFace embedding of `face` in `rgb` (also stored on the face)."""
    crop = arcface_crop(rgb, face.kps)
    blob = ((crop.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
    name = model.session.get_inputs()[0].name
    out = model.run({name: np.ascontiguousarray(blob)})[0]
    face.embedding = np.asarray(out, np.float32).reshape(-1)
    return face.embedding


def largest(faces: list[Face]) -> Face | None:
    """The face with the largest box (what the identity adapters use from a reference)."""
    return max(faces, key=lambda f: f.area) if faces else None


def analyse(det: OnnxModel, rec: OnnxModel | None, rgb: np.ndarray, *, size: int = DET_SIZE,
            threshold: float = DET_THRESHOLD) -> Face | None:
    """The largest face of an image with its embedding (when `rec` is given), or None when no face is found."""
    face = largest(detect(det, rgb, size=size, threshold=threshold))
    if face is not None and rec is not None:
        embed(rec, rgb, face)
    return face


def cosine(a: Face, b: Face) -> float:
    return float(np.dot(a.normed(), b.normed()))
