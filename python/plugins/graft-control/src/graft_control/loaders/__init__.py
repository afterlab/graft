"""Model loaders of the control plugin (registered with `g.model_loader` on import) and the ControlNet dispatch:
`describe_controlnet` reads a file's header and returns the SDXL, SD 1.x, T2I-Adapter or FLUX.1 descriptor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
import torch

from graft_control.loaders.clip_vision import LOADER as CLIP_VISION_LOADER
from graft_control.loaders.clip_vision import clip_vision_descriptor, detect_clip_vision, load_clip_vision
from graft_control.loaders.controlnet import LOADER as CONTROLNET_LOADER
from graft_control.loaders.controlnet import compute_dtype, controlnet_descriptor, detect_controlnet, is_sd2_controlnet, load_controlnet
from graft_control.loaders.flux_controlnet import LOADER as FLUX_CONTROLNET_LOADER
from graft_control.loaders.t2i_adapter import FAMILY as T2I_FAMILY
from graft_control.loaders.t2i_adapter import LOADER as T2I_LOADER
from graft_control.loaders.t2i_adapter import detect_t2i_adapter, is_pickle, load_t2i_adapter, refusal, t2i_adapter_descriptor
from graft_control.loaders.ipadapter import LAYERS_LOADER as IP_LAYERS_LOADER
from graft_control.loaders.ipadapter import PROJ_LOADER as IP_PROJ_LOADER
from graft_control.loaders.ipadapter import detect_ipadapter, ipadapter_descriptors, load_ip_layers, load_ip_projection
from graft_control.loaders.flux_controlnet import (
    DTYPES as FLUX_DTYPES,
    detect_flux_controlnet,
    flux_controlnet_descriptor,
    load_flux_controlnet,
)
from graft_core.loading.state_dict import read_header


def describe_controlnet(path: str | Path, *, sha256: str | None = None, dtype: str = "auto", name: str | None = None) -> dict[str, Any]:
    """The descriptor of any ControlNet file this plugin loads (header only; a pickle can only be a T2I-Adapter, read
    weights-only)."""
    if is_pickle(path):
        return t2i_adapter_descriptor(path, sha256=sha256, dtype=dtype, name=name)
    header, _ = read_header(Path(path))
    if detect_controlnet(header) is not None:
        return controlnet_descriptor(path, sha256=sha256, dtype=dtype, name=name)
    if detect_flux_controlnet(header) is not None:
        return flux_controlnet_descriptor(path, sha256=sha256, dtype=dtype, name=name)
    if is_sd2_controlnet(header):
        raise g.UserError(f"{name or Path(path).name} is an SD 2.x ControlNet (cross-attention width 1024), which is not supported: "
                          "use a ControlNet made for SD 1.x, SDXL or FLUX.1")
    shapes = {k: tuple(v.shape) for k, v in header.items()}
    if detect_t2i_adapter(shapes) is not None or refusal(shapes) is not None:
        return t2i_adapter_descriptor(path, sha256=sha256, dtype=dtype, name=name)
    raise g.UserError(f"{Path(path).name} is not a ControlNet this plugin loads (SDXL or SD 1.x diffusers / union / LDM, SD 1.x "
                      "T2I-Adapter, FLUX.1 XLabs / diffusers)")


def compute_of(descriptor: dict[str, Any]) -> torch.dtype:
    """The dtype a ControlNet descriptor computes in."""
    if "compute_dtype" in descriptor:
        return FLUX_DTYPES[descriptor["compute_dtype"]]
    return compute_dtype(descriptor["dtype"])


__all__ = ["CLIP_VISION_LOADER", "CONTROLNET_LOADER", "FLUX_CONTROLNET_LOADER", "IP_LAYERS_LOADER", "IP_PROJ_LOADER", "T2I_FAMILY", "T2I_LOADER",
           "clip_vision_descriptor", "detect_t2i_adapter", "load_t2i_adapter", "t2i_adapter_descriptor",
           "compute_of", "controlnet_descriptor", "describe_controlnet", "detect_clip_vision", "detect_controlnet", "detect_flux_controlnet",
           "detect_ipadapter", "flux_controlnet_descriptor", "ipadapter_descriptors", "load_clip_vision", "load_controlnet",
           "load_flux_controlnet", "load_ip_layers", "load_ip_projection"]
