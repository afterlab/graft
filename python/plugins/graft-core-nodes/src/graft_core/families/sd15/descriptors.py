"""Descriptors of the SD 1.x components (node-catalog.md 4.3); shared helpers come from `graft_core.family.descriptor`."""

from __future__ import annotations

from graft_core.sdxl.descriptors import checkpoint_dtype, component, derive, file_identity, handle, torch_dtype, vae_dtype

UNET_LOADER = "graft_core.sd15_unet"
CLIP_LOADER = "graft_core.sd15_clip"
DEFAULT_LAST_LAYER = -1  # clip skip 1: the last layer, final layer norm applied

__all__ = ["CLIP_LOADER", "DEFAULT_LAST_LAYER", "UNET_LOADER", "checkpoint_dtype", "component", "derive", "file_identity", "handle",
           "torch_dtype", "vae_dtype"]
