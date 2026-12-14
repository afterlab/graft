"""Descriptors of the SDXL components a loader node returns (node-catalog.md 4.3).

A descriptor is plain JSON: the loader id, the manager key, the arch and what the loader needs to rebuild
the module (file path, content hash, dtype) plus facts the nodes read without loading anything (sampling
block, clip layer, VAE capability). The shared helpers moved to `graft_core.family.descriptor` and are
re-exported here.
"""

from __future__ import annotations

from typing import Any

import torch

from graft_core.family.descriptor import component, derive, file_identity, handle, torch_dtype

UNET_LOADER = "graft_core.sdxl_unet"
CLIP_LOADER = "graft_core.sdxl_clip"
VAE_LOADER = "graft_core.kl_vae"

DEFAULT_LAST_LAYER = -2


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


__all__ = ["CLIP_LOADER", "DEFAULT_LAST_LAYER", "UNET_LOADER", "VAE_LOADER", "checkpoint_dtype", "component", "derive", "file_identity",
           "handle", "sampling_block", "torch_dtype", "vae_dtype"]
