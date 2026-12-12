"""Cheap previews: a latent becomes RGB through a per-architecture linear map (channels × 3, plus a bias);
an image is only downscaled. The result is RGB8 at most `max_side` on the long side.

The maps are fitted from real decodes by the node pack that owns the architecture and shipped next to
the plugin as `preview_matrices.json` (`{"<arch>": {"factors": [[r, g, b], ...], "bias": [r, g, b]}}`),
loaded at init. An architecture without a map gets a neutral fallback (the first three channels,
normalised), which shows structure but not colour."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

_MATRICES: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def register_matrix(arch: str, factors: list[list[float]], bias: list[float] | None = None) -> None:
    f = np.asarray(factors, dtype=np.float32)
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError(f"preview matrix for {arch} must be channels x 3, got {f.shape}")
    _MATRICES[arch] = (f, np.asarray(bias if bias is not None else [0.0, 0.0, 0.0], dtype=np.float32))


def load_matrices(plugin_root: Path) -> list[str]:
    path = plugin_root / "preview_matrices.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    for arch, m in data.items():
        register_matrix(arch, m["factors"], m.get("bias"))
    return list(data)


def matrix_for(arch: str | None) -> tuple[np.ndarray, np.ndarray] | None:
    """The map for `arch`, falling back along the ancestor chain written as dotted ids (flux1.dev → flux1)."""
    while arch:
        if arch in _MATRICES:
            return _MATRICES[arch]
        arch = arch.rpartition(".")[0]
    return None


def _item_hwc_channels_first(t: Any, max_side: int) -> np.ndarray:
    """First batch item of a [B, C, h, w] tensor as float32 [h, w, C], average-pooled to fit
    `max_side` (pooling before the copy keeps the device-to-host transfer small; a linear map
    commutes with pooling, so colours are unchanged)."""
    x = t[0:1]
    if hasattr(x, "detach"):
        x = x.detach().float()
        h, w = x.shape[-2:]
        k = -(-max(h, w) // max_side)
        if k > 1:
            import torch

            x = torch.nn.functional.avg_pool2d(x, k, ceil_mode=True)
        arr = x[0].cpu().numpy()
    else:
        arr = np.asarray(x[0], dtype=np.float32)
        k = -(-max(arr.shape[-2:]) // max_side)
        if k > 1:
            arr = arr[:, ::k, ::k]
    return np.moveaxis(arr, 0, -1)


def _to_u8(rgb: np.ndarray) -> bytes:
    return np.ascontiguousarray((np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)).tobytes()


def latent_rgb(samples: Any, arch: str | None, max_side: int) -> tuple[int, int, bytes]:
    hwc = _item_hwc_channels_first(samples, max_side)
    h, w, c = hwc.shape
    m = matrix_for(arch)
    if m is not None and m[0].shape[0] == c:
        rgb = hwc @ m[0] + m[1]
    else:
        k = min(c, 3)
        sel = hwc[..., :k]
        lo, hi = float(sel.min()), float(sel.max())
        norm = (sel - lo) / (hi - lo) if hi > lo else np.zeros_like(sel)
        rgb = np.repeat(norm, 3, axis=-1) if k == 1 else np.concatenate([norm, np.zeros((h, w, 3 - k), np.float32)], -1)
    return w, h, _to_u8(rgb)


def image_rgb(image: Any, max_side: int) -> tuple[int, int, bytes]:
    """[B, H, W, C] image (C = 1, 3 or 4) → RGB8 of the first item."""
    chw = image[0:1].movedim(-1, 1) if hasattr(image, "movedim") else np.moveaxis(np.asarray(image[0:1]), -1, 1)
    hwc = _item_hwc_channels_first(chw, max_side)
    h, w, c = hwc.shape
    rgb = np.repeat(hwc[..., :1], 3, axis=-1) if c == 1 else hwc[..., :3]
    return w, h, _to_u8(rgb)
