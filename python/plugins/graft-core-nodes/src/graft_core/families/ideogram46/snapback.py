"""Snapback (diffusers `pipelines/ideogram4_6/snapback.py`, Apache-2.0; SOURCE.md): an edit keeps the reference's own
pixels where it changed nothing. The per-pixel change against the reference (mean over RGB, Gaussian-blurred) above a
threshold, or a mask, marks what the edit changed; a smooth feather around it blends the edit into the reference, after
the edit's colours are shifted in Lab so that the ring around the change matches the reference. Written with scipy and
numpy (the release uses OpenCV); the distance is the exact Euclidean one where OpenCV uses its 5 x 5 approximation."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

CHANGE_THRESHOLD = 15.0
BLUR = 8.0
FEATHER = 60.0


def ellipse(size: int) -> np.ndarray:
    """OpenCV's `getStructuringElement(MORPH_ELLIPSE, (size, size))`."""
    r = c = size // 2
    inv = 1.0 / (r * r) if r else 0.0
    out = np.zeros((size, size), bool)
    for i in range(size):
        dy = i - r
        if abs(dy) <= r:
            dx = int(round(c * np.sqrt((r * r - dy * dy) * inv)))
            out[i, max(c - dx, 0):min(c + dx + 1, size)] = True
    return out


_XN, _ZN = 0.950456, 1.088754
_RGB2XYZ = np.array([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]])
_XYZ2RGB = np.linalg.inv(_RGB2XYZ)


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB [..., 3] in 0..1 -> CIE Lab (D65; L 0..100), as OpenCV's float RGB2Lab."""
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = lin @ _RGB2XYZ.T
    xyz = xyz / np.array([_XN, 1.0, _ZN])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    lum = np.where(xyz[..., 1] > 0.008856, 116.0 * f[..., 1] - 16.0, 903.3 * xyz[..., 1])
    return np.stack([lum, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def from_lab(lab: np.ndarray) -> np.ndarray:
    """CIE Lab -> sRGB in 0..1 (unclipped)."""
    lum, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (lum + 16.0) / 116.0
    fx, fz = fy + a / 500.0, fy - b / 200.0

    def inv(t: np.ndarray) -> np.ndarray:
        return np.where(t ** 3 > 0.008856, t ** 3, (t - 16.0 / 116.0) / 7.787)

    y = np.where(lum > 903.3 * 0.008856, fy ** 3, lum / 903.3)
    xyz = np.stack([inv(fx) * _XN, y, inv(fz) * _ZN], axis=-1)
    lin = xyz @ _XYZ2RGB.T
    lin = np.clip(lin, 0.0, None)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def snapback(output: np.ndarray, reference: np.ndarray, mask: np.ndarray | None = None, *, threshold: float = CHANGE_THRESHOLD,
             blur: float = BLUR, feather: float = FEATHER, shade_match: bool = True) -> np.ndarray:
    """`output` and `reference` uint8 [H, W, 3] of the same size, `mask` [H, W] bool (True: changed) or None; uint8 result."""
    out = output.astype(np.float32)
    ref = reference.astype(np.float32)
    d = np.abs(out - ref).mean(-1)
    if blur > 0:
        d = ndimage.gaussian_filter(d, blur, mode="mirror", truncate=4.0)
    core = d >= threshold
    if mask is not None:
        core |= mask
    if feather > 0:
        dist = ndimage.distance_transform_edt(~core) if core.any() else np.full(core.shape, np.inf)
        a = np.clip(1.0 - dist / feather, 0.0, 1.0)
        a = a * a * (3 - 2 * a)
    else:
        a = core.astype(np.float32)
    if shade_match and core.any():
        ring = ndimage.binary_dilation(core, structure=ellipse(2 * max(int(round(feather)), 1) + 1)) & ~core
        if ring.sum() > 50:
            lab_out = to_lab(out.astype(np.uint8) / 255.0)
            lab_ref = to_lab(ref.astype(np.uint8) / 255.0)
            lab_out += lab_ref[ring].mean(0) - lab_out[ring].mean(0)
            out = (np.clip(from_lab(lab_out), 0, 1) * 255).round().astype(np.float32)
    a = a[..., None]
    return (ref * (1 - a) + out * a).clip(0, 255).astype(np.uint8)
