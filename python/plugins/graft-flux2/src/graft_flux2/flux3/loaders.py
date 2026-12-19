"""Model loaders of the FLUX 3 pack: rebuild the transformer, and the prompt upsampler LLM with its GGUF vision file, from
their descriptors (python-sdk.md section 4)."""

from __future__ import annotations

from typing import Any

import graft as g
from torch import nn

from graft_core.flux.descriptors import storage_dtype

from graft_flux2.flux3.network import load_transformer

LOADER = "graft_flux2.flux3_transformer"
UPSAMPLER_LOADER = "graft_flux2.flux3_upsampler"


@g.model_loader(LOADER)
def load_flux3_transformer(descriptor: dict[str, Any]) -> nn.Module:
    model, _info, _report = load_transformer(descriptor["path"], device="cpu", storage=storage_dtype(descriptor.get("weight_dtype", "auto")))
    return model


@g.model_loader(UPSAMPLER_LOADER)
def load_flux3_upsampler(descriptor: dict[str, Any]) -> nn.Module:
    """The core LLM; a GGUF mmproj file, when given, holds the vision tower it attaches on the first picture."""
    from graft_core.text.generate import load_llm

    return load_llm(descriptor["path"], storage=descriptor.get("storage", "auto"), mmproj=descriptor.get("mmproj"), prefer=descriptor.get("encoder"))
