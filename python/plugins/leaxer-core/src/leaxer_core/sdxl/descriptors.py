"""Descriptors of the SDXL components a loader node returns (node-catalog.md 4.3).

A descriptor is plain JSON: the loader id, the manager key, the arch and what the loader needs to rebuild
the module (file path, content hash, dtype) plus facts the nodes read without loading anything (sampling
block, clip layer, VAE capability). The key names the weights only, so a descriptor derived from another
(`ClipSetLastLayer`, `SetFlowShift`) keeps the key and the module stays shared.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import leaxer as lx
import torch

UNET_LOADER = "leaxer_core.sdxl_unet"
CLIP_LOADER = "leaxer_core.sdxl_clip"
VAE_LOADER = "leaxer_core.kl_vae"

DEFAULT_LAST_LAYER = -2
_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def torch_dtype(label: str) -> torch.dtype:
    return _DTYPES[label]


def file_identity(ref: lx.ModelFileRef, path: Path) -> str:
    """The file's content hash from the registry, else a hash of its path, size and modification time."""
    if ref.sha256:
        return ref.sha256
    stat = path.stat()
    return hashlib.sha256(f"{path}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()


def checkpoint_dtype(label: str) -> str:
    """UNet and text encoders: fp16 unless bf16 is asked for."""
    return "bf16" if label == "bf16" else "fp16"


def vae_dtype(label: str) -> str:
    """The SD VAE overflows in fp16, so `auto` is bf16 where the accelerator supports it, else fp32."""
    if label in ("bf16", "fp32"):
        return label
    if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        return "fp32"
    return "bf16"


def sampling_block(prediction) -> dict[str, Any]:
    return {"kind": "discrete", "prediction": prediction.kind, "ztsnr": prediction.ztsnr}


def component(loader: str, part: str, *, ref: lx.ModelFileRef, path: Path, identity: str, dtype: str, arch: str,
              nbytes: int, **extra: Any) -> dict[str, Any]:
    """One component descriptor; `part` tells a single-file checkpoint's UNet, text encoders and VAE apart."""
    return {
        "loader": loader,
        "key": f"{loader}:{identity}:{dtype}",
        "arch": arch,
        "name": f"{ref.name} ({part})" if ref.name else part,
        "bytes": nbytes,
        "path": str(path),
        "sha256": identity,
        "dtype": dtype,
        **extra,
    }


def handle(descriptor: dict[str, Any]) -> lx.ModelHandle:
    return lx.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch=descriptor["arch"])


def derive(source: lx.ModelHandle, **changes: Any) -> lx.ModelHandle:
    """A handle on the same weights with a changed descriptor; the source is never mutated."""
    return handle({**source.descriptor, **changes})
