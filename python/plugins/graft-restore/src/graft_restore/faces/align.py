"""Five-point alignment to the FFHQ 512 template, and the feathered paste of a restored face back into the image."""

from __future__ import annotations

import cv2
import numpy as np

FACE_SIZE = 512
# The FFHQ template for a 512 x 512 crop: left eye, right eye, nose tip, left mouth corner, right mouth corner.
TEMPLATE = np.array(
    [[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935], [201.26117, 371.41043], [313.08905, 371.15118]],
    dtype=np.float64,
)


def similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The 2 x 3 similarity transform (rotation, uniform scale, translation: Umeyama) taking `src` points to `dst`."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    cov = d.T @ s / len(src)
    u, sig, vt = np.linalg.svd(cov)
    flip = np.ones(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        flip[-1] = -1.0
    rot = u @ np.diag(flip) @ vt
    scale = float((sig * flip).sum() / max(s.var(0).sum(), 1e-12))
    m = np.zeros((2, 3))
    m[:, :2] = scale * rot
    m[:, 2] = mu_d - scale * rot @ mu_s
    return m


def apply(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ m[:, :2].T + m[:, 2]


def crop(image: np.ndarray, kps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The aligned 512 x 512 face of float32 RGB `image` and the affine map (image -> crop) used. Where the crop reaches past the
    image it sees the image mirrored, as FFHQ's alignment does: a flat fill bleeds into the result as a rim along the image."""
    m = similarity(kps, TEMPLATE)
    face = cv2.warpAffine(image, m, (FACE_SIZE, FACE_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return face, m


def soft_mask(m_inv: np.ndarray, height: int, width: int, scale: float) -> np.ndarray:
    """The paste mask in image space: the crop's square warped back, eroded and blurred so the seam is a gradual blend."""
    mask = cv2.warpAffine(np.ones((FACE_SIZE, FACE_SIZE), np.float32), m_inv, (width, height), flags=cv2.INTER_LINEAR)
    k = max(1, int(2 * scale))
    mask = cv2.erode(mask, np.ones((k, k), np.uint8))
    edge = max(1, int(np.sqrt(float(mask.sum())) // 20))
    mask = cv2.erode(mask, np.ones((edge * 2, edge * 2), np.uint8))
    blur = edge * 2 + 1
    return cv2.GaussianBlur(mask, (blur, blur), 0)[..., None]


def paste(base: np.ndarray, face: np.ndarray, m: np.ndarray, scale: float, opacity: float) -> np.ndarray:
    """Put the restored 512 x 512 `face` back into `base` (the image already resized by `scale`): the crop map `m`
    (original image -> crop) is scaled to the base and inverted; `opacity` 1 is the full network result, 0 leaves `base`."""
    h, w = base.shape[:2]
    ms = m.copy()
    ms[:, :2] /= scale  # base pixel -> original pixel -> crop, by pixel centres: x = (X + 0.5) / scale - 0.5
    ms[:, 2] = m[:, 2] + m[:, :2].sum(1) * (0.5 / scale - 0.5)
    full = np.vstack([ms, [0, 0, 1]])
    inv = np.linalg.inv(full)[:2]
    warped = cv2.warpAffine(face, inv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = soft_mask(inv, h, w, scale) * float(opacity)
    return base * (1.0 - mask) + warped * mask
