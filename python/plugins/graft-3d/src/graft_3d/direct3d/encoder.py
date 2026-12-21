"""The Direct3D-V3 image context: DINOv3 ViT-H+/16 tokens from four layers (the release's
`direct3d/models/image_encoder.py` and `direct3d/utils/image.py`, MIT; see SOURCE.md), with transformers' Apache-2.0
`dinov3_vit` classes.

The picture is cut to its object's box (alpha > 0), composited on grey 127 by its alpha, its channels reversed (the release
feeds BGR), padded to a white square and resized to 1536 px. For a stage it is resized again to the stage's size (bicubic,
antialiased), normalised with the ImageNet mean and std, and every token (class, registers, patches) after layers
n/8, n/4, n/2 and n of the n-layer ViT (4, 8, 16 and 32 for ViT-H+), each through the model's final norm, is concatenated:
four times the width (5120).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_3d.pixal3d.encoder import dino_config
from graft_3d.trellis2 import dino
from graft_core.toolkit.attention import hf_impl
from graft_core.toolkit.descriptors import file_identity
from graft_core.toolkit.weights import LoadError, assign_weights, empty_module, open_state_dict, read_header

LOADER = "graft_3d.direct3d_encoder"
ARCH = "direct3d_v3_encoder"
DTYPES = dino.DTYPES
PREPARED = 1536
MEAN = torch.tensor(dino.MEAN).view(1, 3, 1, 1)
STD = torch.tensor(dino.STD).view(1, 3, 1, 1)


def config_of(header: dict[str, Any]) -> dict[str, Any]:
    """DINOv3 ViT config from a header; a gated MLP (ViT-H+, ViT-7B) is SwiGLU (silu), as in the official configs."""
    cfg = dino_config(header)
    if cfg["use_gated_mlp"]:
        cfg["hidden_act"] = "silu"
    return cfg


def feature_layers(depth: int) -> tuple[int, ...]:
    if depth % 8:
        raise g.ModelLoadError(f"the image encoder has {depth} layers; Direct3D-V3 reads layers n/8, n/4, n/2 and n, so it needs a multiple of 8")
    return depth // 8, depth // 4, depth // 2, depth


def describe(path: Path, *, ref: g.ModelFileRef | None = None, dtype: str = "bf16") -> dict[str, Any]:
    header, _ = read_header(path)
    if "embeddings.register_tokens" not in header or "embeddings.patch_embeddings.weight" not in header:
        raise g.ModelLoadError(f"{path.name} is not a DINOv3 ViT file (no embeddings.register_tokens)")
    if dtype not in DTYPES:
        raise g.UserError(f"dtype must be one of {list(DTYPES)}, got {dtype!r}")
    cfg = config_of(header)
    feature_layers(cfg["num_hidden_layers"])
    identity = file_identity(ref, path) if ref is not None else str(path)
    nbytes = sum(torch.Size(t.shape).numel() for t in header.values()) * DTYPES[dtype].itemsize
    return {"loader": LOADER, "key": f"{LOADER}:{identity}:{dtype}", "arch": ARCH, "name": (ref.name if ref else None) or path.name,
            "bytes": nbytes, "path": str(path), "sha256": identity, "dtype": dtype, "config": cfg}


@g.model_loader(LOADER)
def load_encoder(descriptor: dict[str, Any]) -> nn.Module:
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    cfg = DINOv3ViTConfig(**descriptor["config"])
    cfg._attn_implementation = hf_impl()
    module = empty_module(lambda: DINOv3ViTModel(cfg))
    expected = set(module.state_dict())
    dtype = DTYPES[descriptor["dtype"]]
    state = {}
    for k, v in open_state_dict(descriptor["path"]).items():
        if k not in expected and f"model.{k}" in expected:  # transformers 4.56 names -> the module's
            k = f"model.{k}"
        state[k] = v.to(dtype) if v.is_floating_point() else v
    try:
        assign_weights(module, state, device="cpu")
    except LoadError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', 'DINOv3')}: {err}") from err
    return module.eval().requires_grad_(False)


def prepare(rgb: np.ndarray, alpha: np.ndarray | None) -> torch.Tensor:
    """The release's `prepare_image`: `[H, W, 3]` uint8 and `[H, W]` uint8 alpha -> `[1, 3, 1536, 1536]` in 0..1 (BGR)."""
    from PIL import Image

    if alpha is None:
        alpha = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    rgba = np.concatenate([rgb, alpha[..., None]], axis=-1)
    fg = rgba[:, :, 3] > 0
    if fg.mean() >= 0.001:
        rows, cols = np.where(fg)
        rgba = rgba[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    a = rgba[:, :, 3:] / 255.0
    composed = (127 * (1 - a) + rgba[:, :, :3] * a).astype(np.uint8)[:, :, ::-1]
    h, w = composed.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    square = np.full((side, side, 3), 255, dtype=np.uint8)
    square[top : top + h, left : left + w] = composed
    pil = Image.fromarray(square).resize((PREPARED, PREPARED), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255).permute(2, 0, 1)[None]


@torch.no_grad()
def features(model: nn.Module, pixels: torch.Tensor, size: int) -> torch.Tensor:
    """`[L, 4 C]` tokens of the prepared `pixels` at `size` px (on the model's device, its dtype)."""
    weight = model.embeddings.patch_embeddings.weight
    x = pixels.to(weight.device, torch.float32)
    if x.shape[-2:] != (size, size):
        x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False, antialias=True)
    x = ((x - MEAN.to(x.device)) / STD.to(x.device)).to(weight.dtype)
    h = model.embeddings(x, bool_masked_pos=None)
    pos = dino._rotary(model)(x)
    layers = dino._layers(model)
    wanted = set(feature_layers(len(layers)))
    out = []
    for depth, layer in enumerate(layers, start=1):
        h = layer(h, position_embeddings=pos)
        if depth in wanted:
            out.append(model.norm(h))
    return torch.cat(out, dim=-1)[0]
