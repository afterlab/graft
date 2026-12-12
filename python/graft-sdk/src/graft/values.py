"""Value classes nodes receive and return. Tensors use torch when the worker provides it; the SDK
itself imports nothing heavy. Layouts: Image [B,H,W,C] float32 0..1, Mask [B,H,W], Latent [B,C,h,w]
in model space (VAE scale/shift already applied; VAE nodes own the conversion).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


@dataclass
class ImageValue:
    tensor: "torch.Tensor"


@dataclass
class MaskValue:
    tensor: "torch.Tensor"


@dataclass
class LatentValue:
    samples: "torch.Tensor"
    arch: str
    noise_mask: "torch.Tensor | None" = None
    batch_index: list[int] | None = None


@dataclass
class CondEntry:
    cross_attn: "torch.Tensor"
    pooled: "torch.Tensor | None" = None
    # time_ids, guidance, mask, area, strength, ...
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConditioningValue:
    arch: str
    entries: list[CondEntry]


@dataclass
class ModelHandle:
    """Model / Clip / Vae / upscale values: a descriptor the worker's model manager can
    (re)materialise. Never mutate the live module; derive a new descriptor (e.g. add a LoRA patch)."""

    descriptor: dict[str, Any]
    key: str
    arch: str


@dataclass
class ModelFileRef:
    """A resolved `ModelFile<kind>` input. `path` is host-translated (and long-path safe on Windows)."""

    path: Path
    sha256: str | None
    name: str
    kind: str
    arch: str | None


@dataclass
class FileValue:
    path: Path
    mime: str
    meta: dict[str, Any] = field(default_factory=dict)
