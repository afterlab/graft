"""DINOv3 ViT image encoders for TRELLIS.2 conditioning: folder loader (transformers' Apache-2.0 `dinov3_vit` classes) and
the release's image preparation and feature read-out (ported from microsoft/TRELLIS.2 `modules/image_feature_extractor.py`
and `pipelines/trellis2_image_to_3d.py`, MIT; see SOURCE.md).

Features are every token (class, registers, patches) after the last layer, layer-normed without affine weights (the model's
own final norm is not used). The image is cropped to its alpha's bounding box (alpha > 0.8, square around the centre),
premultiplied by alpha, resized with Lanczos and normalised with the ImageNet mean and std, as in the release.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_core.components.attention import hf_impl
from graft_core.loading.meta import LoadError, assign_weights, empty_module
from graft_core.loading.state_dict import open_state_dict, read_header

LOADER = "graft_3d.dinov3"
ARCH = "dinov3"
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def _weights(folder: Path) -> Path:
    files = sorted(folder.glob("*.safetensors"))
    if len(files) != 1:
        raise g.ModelLoadError(f"{folder.name}: expected one .safetensors file in the DINOv3 folder, found {len(files)}")
    return files[0]


def describe(ref: g.ModelDirRef, dtype: str = "fp32") -> dict[str, Any]:
    folder = Path(ref.path)
    try:
        config = ref.config()
    except (OSError, ValueError) as err:
        raise g.ModelLoadError(f"{folder.name}: no readable config.json ({err})") from err
    if config.get("model_type") != "dinov3_vit":
        raise g.ModelLoadError(f"{folder.name}: config.json model_type is {config.get('model_type')!r}, expected 'dinov3_vit'")
    if dtype not in DTYPES:
        raise g.UserError(f"dtype must be one of {list(DTYPES)}, got {dtype!r}")
    weights = _weights(folder)
    header, _ = read_header(weights)
    nbytes = sum(torch.Size(t.shape).numel() for t in header.values()) * DTYPES[dtype].itemsize
    identity = ref.sha256 or str(folder)
    return {"loader": LOADER, "key": f"{LOADER}:{identity}:{dtype}", "arch": ARCH, "name": ref.name or folder.name, "bytes": nbytes,
            "path": str(weights), "sha256": identity, "dtype": dtype, "config": config}


def _rename(state: dict[str, torch.Tensor], expected: set[str]) -> dict[str, torch.Tensor]:
    """Checkpoint names (`layer.N.*`, as saved by transformers 4.56) to the module's (`model.layer.N.*` in newer releases)."""
    out = {}
    for k, v in state.items():
        if k not in expected and f"model.{k}" in expected:
            k = f"model.{k}"
        out[k] = v
    return out


@g.model_loader(LOADER)
def load_dinov3(descriptor: dict[str, Any]) -> nn.Module:
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    raw = {k: v for k, v in descriptor["config"].items() if k not in ("architectures", "transformers_version", "torch_dtype", "model_type")}
    config = DINOv3ViTConfig(**raw)
    config._attn_implementation = hf_impl()
    module = empty_module(lambda: DINOv3ViTModel(config))
    expected = set(module.state_dict().keys())
    state = _rename(open_state_dict(descriptor["path"]), expected)
    try:
        assign_weights(module, state, device="cpu", dtype=DTYPES[descriptor["dtype"]])
    except LoadError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', 'DINOv3')}: {err}") from err
    return module.eval().requires_grad_(False)


def _layers(model: nn.Module) -> nn.ModuleList:
    return model.model.layer if hasattr(model, "model") and hasattr(model.model, "layer") else model.layer


def _rotary(model: nn.Module) -> nn.Module:
    return model.rotary_emb if hasattr(model, "rotary_emb") else model.rope_embeddings


@torch.no_grad()
def features(model: nn.Module, pixels: torch.Tensor) -> torch.Tensor:
    """`[B, L, C]` layer-normed last hidden states of normalised `pixels [B, 3, H, W]`."""
    dtype = model.embeddings.patch_embeddings.weight.dtype
    x = pixels.to(dtype)
    h = model.embeddings(x, bool_masked_pos=None)
    pos = _rotary(model)(x)
    for layer in _layers(model):
        h = layer(h, position_embeddings=pos)
    return F.layer_norm(h.float(), h.shape[-1:])


def prepare(image: torch.Tensor, alpha: torch.Tensor | None, size: int, *, crop: bool = True) -> tuple[torch.Tensor, tuple[int, int, int, int] | None]:
    """The release's preparation of one `[H, W, 3]` image (and `[H, W]` alpha) as `[1, 3, size, size]` normalised pixels,
    with the crop box used (None without alpha or crop)."""
    from PIL import Image

    rgb = (image.clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    if alpha is None:
        pil = Image.fromarray(rgb, "RGB")
        box = None
    else:
        a = (alpha.clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
        pil = Image.fromarray(np.dstack([rgb, a]), "RGBA")
        largest = max(pil.size)
        if largest > 1024:
            s = 1024 / largest
            pil = pil.resize((int(pil.width * s), int(pil.height * s)), Image.Resampling.LANCZOS)
        arr = np.array(pil)
        box = None
        if crop:
            ys, xs = np.nonzero(arr[:, :, 3] > 0.8 * 255)
            if xs.size == 0:
                raise g.UserError("the mask leaves nothing of the object (no pixel above 0.8); remove the background first")
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            side = int(max(x1 - x0, y1 - y0))
            box = (int(cx - side // 2), int(cy - side // 2), int(cx + side // 2), int(cy + side // 2))
            pil = pil.crop(box)
        out = np.array(pil).astype(np.float32) / 255
        out = out[:, :, :3] * out[:, :, 3:4]
        pil = Image.fromarray((out * 255).astype(np.uint8))
    pil = pil.resize((size, size), Image.Resampling.LANCZOS)
    x = torch.from_numpy(np.array(pil.convert("RGB")).astype(np.float32) / 255).permute(2, 0, 1)[None]
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    return (x - mean) / std, box
