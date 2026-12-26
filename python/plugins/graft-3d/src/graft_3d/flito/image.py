# Adapted from OzzyGT/flito_custom_blocks (Copyright 2026 The HuggingFace Team, Apache-2.0), encoders.py and image_adapter_flito.py; see SOURCE.md.
"""FLiTo's image tokens: the picture's preparation (as the FLiTo demo of apple-aiml-research/ml-flito does it), DINOv2-L with registers
(transformers' Apache-2.0 Dinov2WithRegistersModel), and the image adapter.

Preparation: a square crop around the picture's centre that holds the object (alpha > 0.8) at `fill_ratio` of its side, zero padding
where the crop leaves the picture, then an area resize of the premultiplied colour and of the alpha to 518 x 518 (OpenCV's INTER_AREA
weights, float32-rounded as OpenCV's are), and the colour made straight again. Tokens: for each of the 1 + 4 + 37 x 37 positions, the
DINOv2 outputs of blocks 4, 11, 17 and 23 of the ImageNet-normalised premultiplied colour, concatenated and layer-normed without
weights, beside a learned patch embedding of (that colour, alpha); the class and register tokens get learned rows instead.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RESOLUTION = 518  # the adapter's patch embedding fixes it: 37 x 37 patches of 14
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class AdapterConfig:
    patch_size: int = 14
    in_channels: int = 4
    embed_dim: int = 1024
    num_prefix_tokens: int = 5
    dino_layers: tuple[int, ...] = (4, 11, 17, 23)

    def to_json(self) -> dict:
        return asdict(self)


def crop_box(alpha: np.ndarray, fill_ratio: float) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """The square crop centred on the picture's centre that holds the object (alpha > 0.8) at `fill_ratio` of its side: its corners
    clipped to the picture, and the zero padding (top, bottom, left, right) that makes it square again."""
    h, w = alpha.shape
    rows = np.where((alpha > 0.8).any(axis=1))[0]
    cols = np.where((alpha > 0.8).any(axis=0))[0]
    if rows.size == 0:
        raise ValueError("the mask leaves nothing of the object (no pixel above 0.8): FLiTo needs the object cut out")
    cx, cy = w / 2, h / 2
    half = max(abs(cols[-1] - cx), abs(cols[0] - cx), abs(rows[-1] - cy), abs(rows[0] - cy))
    side = half * 2
    crop = int(side / fill_ratio)
    pad = (crop - side) * 0.5
    x1, y1 = int(cx - side / 2 - pad), int(cy - side / 2 - pad)
    x2, y2 = x1 + crop, y1 + crop
    return (max(0, x1), max(0, y1), min(w, x2), min(h, y2)), (max(0, -y1), max(0, y2 - h), max(0, -x1), max(0, x2 - w))


def area_weights(src: int, dst: int) -> np.ndarray:
    """`[dst, src]` weights of an area resize along one axis as OpenCV's INTER_AREA computes them: each source pixel's exact overlap
    when shrinking, linear interpolation between neighbours when enlarging; rounded to float32 like OpenCV's."""
    weights = np.zeros((dst, src))
    scale = src / dst
    if scale >= 1:
        for i in range(dst):
            start, end = i * scale, (i + 1) * scale
            for j in range(int(np.floor(start)), min(int(np.ceil(end)), src)):
                weights[i, j] = min(end, j + 1) - max(start, j)
        return (weights / scale).astype(np.float32).astype(np.float64)
    inv = dst / src
    for i in range(dst):
        j = int(np.floor(i * scale))
        frac = np.float32((i + 1) - (j + 1) * inv)
        frac = np.float32(0) if frac <= 0 else frac - np.float32(np.floor(frac))
        weights[i, min(j, src - 1)] += np.float32(1) - frac
        weights[i, min(j + 1, src - 1)] += frac
    return weights


def area_resize(image: np.ndarray, size: int) -> np.ndarray:
    h, w = image.shape[:2]
    rows = np.tensordot(area_weights(h, size), image, axes=(1, 0))
    return np.moveaxis(np.tensordot(area_weights(w, size), rows, axes=(1, 1)), 0, 1)


def prepare(rgb: torch.Tensor, alpha: torch.Tensor, fill_ratio: float) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    """One picture `[H, W, 3]` and its alpha `[H, W]` (0..1, taken at 8 bits as a PNG holds them) -> `[1, 4, 518, 518]` straight RGBA
    in [0, 1] with the object centred, and the crop box."""
    rgba = np.dstack([(rgb.clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8), (alpha.clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)])
    (x1, y1, x2, y2), (top, bottom, left, right) = crop_box(rgba[..., 3] / 255.0, fill_ratio)
    rgba = np.pad(rgba[y1:y2, x1:x2], ((top, bottom), (left, right), (0, 0)))
    a = rgba[..., 3] / 255.0
    pre = area_resize(rgba[..., :3] / 255.0 * a[..., None], RESOLUTION)
    a = np.clip(area_resize(a, RESOLUTION), 0.0, 1.0)
    straight = np.divide(pre, a[..., None], out=np.zeros_like(pre), where=a[..., None] >= 1.0 / 255.0)
    out = np.concatenate([np.clip(straight, 0.0, 1.0), a[..., None]], axis=-1).astype(np.float32)
    return torch.from_numpy(out).permute(2, 0, 1)[None].contiguous(), (x1, y1, x2, y2)


class ImageAdapter(nn.Module):
    def __init__(self, cfg: AdapterConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = nn.Conv2d(cfg.in_channels, cfg.embed_dim, kernel_size=cfg.patch_size, stride=cfg.patch_size)
        self.prefix_tokens = nn.Parameter(torch.zeros(cfg.num_prefix_tokens, cfg.embed_dim))

    def forward(self, hidden: tuple[torch.Tensor, ...], pixels: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        """DINOv2's hidden states (embeddings first, then one per block), the normalised premultiplied colour `[B, 3, H, W]` and alpha
        `[B, 1, H, W]` -> `[B, prefix + patches, 4 x 1024 + 1024]` tokens."""
        dino = torch.cat([hidden[i + 1] for i in self.cfg.dino_layers], dim=-1)
        dino = F.layer_norm(dino, dino.shape[-1:])
        patches = self.patch_embed(torch.cat([pixels, alpha], dim=1).to(self.patch_embed.weight.dtype)).flatten(2).transpose(1, 2)
        learned = torch.cat([self.prefix_tokens[None].expand(patches.shape[0], -1, -1), patches], dim=1)
        return torch.cat([dino.to(learned.dtype), learned], dim=-1)


def dinov2(config: dict) -> nn.Module:
    """DINOv2 with registers from its config.json, built on the meta device by the caller (transformers' classes)."""
    from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel

    from graft_core.toolkit.attention import hf_impl

    raw = {k: v for k, v in config.items() if k not in ("architectures", "transformers_version", "torch_dtype", "model_type")}
    cfg = Dinov2WithRegistersConfig(**raw)
    cfg._attn_implementation = hf_impl()
    return Dinov2WithRegistersModel(cfg)


@torch.no_grad()
def tokens(encoder: nn.Module, adapter: ImageAdapter, rgba: torch.Tensor) -> torch.Tensor:
    """Straight RGBA `[B, 4, 518, 518]` -> FLiTo's image tokens."""
    rgba = rgba.float()
    alpha = rgba[:, 3:4]
    mean = rgba.new_tensor(MEAN)[None, :, None, None]
    std = rgba.new_tensor(STD)[None, :, None, None]
    pixels = (rgba[:, :3] * alpha - mean) / std
    dtype = encoder.embeddings.patch_embeddings.projection.weight.dtype
    hidden = encoder(pixel_values=pixels.to(dtype), output_hidden_states=True).hidden_states
    return adapter(hidden, pixels, alpha)
