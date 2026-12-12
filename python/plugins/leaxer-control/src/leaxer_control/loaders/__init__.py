"""Model loaders of the control plugin (registered with `lx.model_loader` on import) and the ControlNet dispatch:
`describe_controlnet` reads a file's header and returns the SDXL or FLUX.1 descriptor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import leaxer as lx
import torch

from leaxer_control.loaders.clip_vision import LOADER as CLIP_VISION_LOADER
from leaxer_control.loaders.clip_vision import clip_vision_descriptor, detect_clip_vision, load_clip_vision
from leaxer_control.loaders.controlnet import LOADER as CONTROLNET_LOADER
from leaxer_control.loaders.controlnet import compute_dtype, controlnet_descriptor, detect_controlnet, load_controlnet
from leaxer_control.loaders.flux_controlnet import LOADER as FLUX_CONTROLNET_LOADER
from leaxer_control.loaders.ipadapter import LAYERS_LOADER as IP_LAYERS_LOADER
from leaxer_control.loaders.ipadapter import PROJ_LOADER as IP_PROJ_LOADER
from leaxer_control.loaders.ipadapter import detect_ipadapter, ipadapter_descriptors, load_ip_layers, load_ip_projection
from leaxer_control.loaders.flux_controlnet import (
    DTYPES as FLUX_DTYPES,
    detect_flux_controlnet,
    flux_controlnet_descriptor,
    load_flux_controlnet,
)
from leaxer_core.loading.state_dict import read_header


def describe_controlnet(path: str | Path, *, sha256: str | None = None, dtype: str = "auto", name: str | None = None) -> dict[str, Any]:
    """The descriptor of any ControlNet file this plugin loads (header only)."""
    header, _ = read_header(Path(path))
    if detect_controlnet(header) is not None:
        return controlnet_descriptor(path, sha256=sha256, dtype=dtype, name=name)
    if detect_flux_controlnet(header) is not None:
        return flux_controlnet_descriptor(path, sha256=sha256, dtype=dtype, name=name)
    raise lx.UserError(f"{Path(path).name} is not a ControlNet this plugin loads (SDXL diffusers / union / LDM, FLUX.1 XLabs / diffusers)")


def compute_of(descriptor: dict[str, Any]) -> torch.dtype:
    """The dtype a ControlNet descriptor computes in."""
    if "compute_dtype" in descriptor:
        return FLUX_DTYPES[descriptor["compute_dtype"]]
    return compute_dtype(descriptor["dtype"])


__all__ = ["CLIP_VISION_LOADER", "CONTROLNET_LOADER", "FLUX_CONTROLNET_LOADER", "IP_LAYERS_LOADER", "IP_PROJ_LOADER", "clip_vision_descriptor",
           "compute_of", "controlnet_descriptor", "describe_controlnet", "detect_clip_vision", "detect_controlnet", "detect_flux_controlnet",
           "detect_ipadapter", "flux_controlnet_descriptor", "ipadapter_descriptors", "load_clip_vision", "load_controlnet",
           "load_flux_controlnet", "load_ip_layers", "load_ip_projection"]
