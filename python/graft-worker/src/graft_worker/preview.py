"""Cheap previews: a latent becomes RGB through a per-architecture map; an image is only downscaled. The
result is RGB8 at most `max_side` on the long side.

The maps are fitted from real decodes by the node pack that owns the architecture and shipped next to
the plugin as `preview_matrices.json`, loaded at init:
`{"<arch>": {"factors": [[r, g, b], ...], "bias": [r, g, b], "layers": [...]}}`. `factors` + `bias` is a
per-pixel linear map (channels × 3). The optional `layers` is a small convolution stack run at latent
resolution before the preview is downscaled: each layer is `{"kernel": [ky][kx][in][out], "bias": [out],
"act": "silu" | absent}` with odd square kernels and edge-replicating padding; the last layer has 3
outputs. When `layers` is present it is used and `factors` is the fallback for readers without it. An
architecture without a map gets a neutral fallback (the first three channels, normalised), which shows
structure but not colour."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import graft as g
import graft.preview
import numpy as np

from graft_worker import taehv, taesd

_MATRICES: dict[str, tuple[np.ndarray, np.ndarray]] = {}
_LAYERS: dict[str, list[tuple[np.ndarray, np.ndarray, str | None]]] = {}
_OWNERS: dict[str, str] = {}  # arch -> the plugin root whose map it is
# These sample in the latent space of another architecture (the same VAE, scale and shift): without a map of their own they take its.
_SAME_LATENTS = {"zimage": "flux1"}
_ACTS = {None: lambda v: v, "silu": lambda v: v * 0.5 * (1.0 + np.tanh(0.5 * v))}


def register_matrix(arch: str, factors: list[list[float]], bias: list[float] | None = None) -> None:
    f = np.asarray(factors, dtype=np.float32)
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError(f"preview matrix for {arch} must be channels x 3, got {f.shape}")
    _MATRICES[arch] = (f, np.asarray(bias if bias is not None else [0.0, 0.0, 0.0], dtype=np.float32))


def register_layers(arch: str, layers: list[dict[str, Any]]) -> None:
    parsed, width = [], None
    for i, layer in enumerate(layers):
        k = np.asarray(layer["kernel"], dtype=np.float32)
        act = layer.get("act")
        if k.ndim != 4 or k.shape[0] != k.shape[1] or k.shape[0] % 2 == 0 or (width is not None and k.shape[2] != width):
            raise ValueError(f"preview layer {i} for {arch}: kernel must be [k][k][in][out] with odd k chained, got {k.shape}")
        if act not in _ACTS:
            raise ValueError(f"preview layer {i} for {arch}: unknown act {act!r}")
        width = k.shape[3]
        parsed.append((k, np.asarray(layer.get("bias", [0.0] * width), dtype=np.float32), act))
    if width != 3:
        raise ValueError(f"preview layers for {arch} must end in 3 outputs, got {width}")
    _LAYERS[arch] = parsed


def load_matrices(plugin_root: Path) -> list[str]:
    """Takes the maps of a plugin. Gives the architectures it has one for although a plugin before it had: the first map stays."""
    path = plugin_root / "preview_matrices.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    root = str(plugin_root)
    taken = [arch for arch in data if _OWNERS.setdefault(arch, root) != root]
    for arch, m in data.items():
        if arch in taken:
            continue
        register_matrix(arch, m["factors"], m.get("bias"))
        if m.get("layers"):
            register_layers(arch, m["layers"])
    return taken


def _lookup(table: dict[str, Any], arch: str | None) -> Any:
    while arch:
        for name in (arch, _SAME_LATENTS.get(arch)):
            if name in table:
                return table[name]
        arch = arch.rpartition(".")[0]
    return None


def matrix_for(arch: str | None) -> tuple[np.ndarray, np.ndarray] | None:
    """The map for `arch`, falling back along the ancestor chain written as dotted ids (flux1.dev → flux1)."""
    return _lookup(_MATRICES, arch)


def _run_layers(hwc: np.ndarray, layers: list[tuple[np.ndarray, np.ndarray, str | None]]) -> np.ndarray:
    """[h, w, C] -> [h, w, 3]: each layer sums its k×k taps as shifted views of the edge-padded input."""
    x = hwc
    for kernel, bias, act in layers:
        k, r = kernel.shape[0], kernel.shape[0] // 2
        h, w = x.shape[:2]
        pad = np.pad(x, ((r, r), (r, r), (0, 0)), mode="edge") if r else x
        out = np.broadcast_to(bias, (h, w, bias.shape[0])).copy()
        for dy in range(k):
            for dx in range(k):
                out += pad[dy : dy + h, dx : dx + w] @ kernel[dy, dx]
        x = _ACTS[act](out)
    return x


def _pool(rgb: np.ndarray, max_side: int) -> np.ndarray:
    k = -(-max(rgb.shape[:2]) // max_side)
    if k <= 1:
        return rgb
    h, w = rgb.shape[:2]
    ph, pw = -(-h // k) * k, -(-w // k) * k
    padded = np.pad(rgb, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
    return padded.reshape(ph // k, k, pw // k, k, 3).mean(axis=(1, 3))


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


_METHOD = "latent_rgb"


def configure(method: str) -> None:
    """The worker's preview method: `latent_rgb` (linear map), `taesd` (tiny decoder where its weights exist,
    else the linear map) or `none` (handled by the caller)."""
    global _METHOD
    _METHOD = method


def _taesd_rgb(samples: Any, arch: str | None, max_side: int, progress: float = 1.0) -> tuple[int, int, bytes] | None:
    name = taesd.weight_name(arch)
    if name is None or not hasattr(samples, "detach") or samples.ndim != 4:
        return None
    try:
        import torch

        net = taesd.decoder_for(torch, name, samples.device)
        if net is None or net[1].in_channels != samples.shape[1]:
            return None
        share = taesd.colour_share(arch, progress)
        colour = None
        if share > 0.0 and (mapped := _map_full(samples, arch)) is not None:
            colour = torch.from_numpy(mapped)
        rgb = taesd.decode(torch, net, samples, arch, colour, share).numpy()
    except Exception as e:  # a bad or mismatched file never breaks a run
        if name not in taesd.failed:
            taesd.failed.add(name)
            logging.getLogger("graft.preview").warning("%s preview decoder failed (%s): using the linear map", name, e)
        return None
    rgb = _pool(rgb, max_side)
    return rgb.shape[1], rgb.shape[0], _to_u8(rgb)


def _taehv_rgb(samples: Any, arch: str | None, max_side: int) -> tuple[int, int, bytes] | None:
    name = taehv.weight_name(arch)
    if name is None or not hasattr(samples, "detach"):
        return None
    try:
        import torch

        dec = taehv.decoder_for(torch, name, samples.device)
        if dec is None or dec.latent_channels != samples.shape[1]:
            return None
        rgb = taehv.first_frame(torch, dec, samples).numpy()
    except Exception as e:  # a bad or mismatched file never breaks a run
        if name not in taehv.failed:
            taehv.failed.add(name)
            logging.getLogger("graft.preview").warning("%s preview decoder failed (%s): using the linear map", name, e)
        return None
    rgb = _pool(rgb, max_side)
    return rgb.shape[1], rgb.shape[0], _to_u8(rgb)


def latent_rgb(samples: Any, arch: str | None, max_side: int, progress: float = 1.0) -> tuple[int, int, bytes]:
    """A video latent [B, C, T, h, w] previews batch item 0, latent frame 0 (a tiny video decoder with the
    `taesd` method where its weights exist, else the same per-architecture map as an image latent). `progress`
    (0..1, how far the sampler is) lets a tiny image decoder that tints unfinished steps take its colour from the map."""
    if samples.ndim == 5:
        if _METHOD == "taesd":
            out = _taehv_rgb(samples, arch, max_side)
            if out is not None:
                return out
        samples = samples[0:1, :, 0]
    if _METHOD == "taesd":
        out = _taesd_rgb(samples, arch, max_side, progress)
        if out is not None:
            return out
    return _mapped(samples, arch, max_side)


def _map_full(samples: Any, arch: str | None) -> np.ndarray | None:
    """Batch item 0 of a [B, C, h, w] latent through the architecture's map, one pixel per latent cell, as float32
    [h, w, 3] in 0..1; None when the architecture has no map for this many channels."""
    layers = _lookup(_LAYERS, arch)
    if layers is not None and layers[0][0].shape[2] == samples.shape[1]:
        rgb = _run_layers(_item_hwc_channels_first(samples, max(samples.shape[-2:])), layers)
    elif (m := matrix_for(arch)) is not None and m[0].shape[0] == samples.shape[1]:
        rgb = _item_hwc_channels_first(samples, max(samples.shape[-2:])) @ m[0] + m[1]
    else:
        return None
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def _mapped(samples: Any, arch: str | None, max_side: int) -> tuple[int, int, bytes]:
    """Batch item 0 of a [B, C, h, w] latent through its architecture's map."""
    layers = _lookup(_LAYERS, arch)
    channels = samples.shape[1]
    if layers is not None and layers[0][0].shape[2] == channels:
        # A spatial map is fitted at latent resolution, so it runs there and the RGB is pooled afterwards.
        full = _item_hwc_channels_first(samples, max(samples.shape[-2:]))
        rgb = _pool(_run_layers(full, layers), max_side)
        return rgb.shape[1], rgb.shape[0], _to_u8(rgb)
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


def _pictures(latent: g.LatentValue) -> g.ImageValue:
    """`graft.latent_rgb`: every batch item through the map, one pixel per latent cell."""
    import torch

    samples = latent.samples[:, :, 0] if latent.samples.ndim == 5 else latent.samples
    if samples.ndim != 4:
        raise g.UserError(f"only image and video latents have a picture, got a latent of shape {tuple(latent.samples.shape)}")
    out = []
    for item in samples.split(1):
        w, h, rgb = _mapped(item, latent.arch, max(item.shape[-2:]))
        out.append(torch.frombuffer(bytearray(rgb), dtype=torch.uint8).reshape(h, w, 3).float() / 255.0)
    return g.ImageValue(torch.stack(out))


graft.preview.provide(_pictures)


def image_rgb(image: Any, max_side: int) -> tuple[int, int, bytes]:
    """[B, H, W, C] image (C = 1, 3 or 4) → RGB8 of the first item."""
    chw = image[0:1].movedim(-1, 1) if hasattr(image, "movedim") else np.moveaxis(np.asarray(image[0:1]), -1, 1)
    hwc = _item_hwc_channels_first(chw, max_side)
    h, w, c = hwc.shape
    rgb = np.repeat(hwc[..., :1], 3, axis=-1) if c == 1 else hwc[..., :3]
    return w, h, _to_u8(rgb)
