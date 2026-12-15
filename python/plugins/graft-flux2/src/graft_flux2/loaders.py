"""Model loader of the FLUX.2 transformer: rebuild the module from its descriptor (python-sdk.md section 4)."""

from __future__ import annotations

from typing import Any

import graft as g
from torch import nn

from graft_core.flux.descriptors import storage_dtype

from graft_flux2.network import load_transformer

LOADER = "graft_flux2.transformer"


@g.model_loader(LOADER)
def load_flux2_transformer(descriptor: dict[str, Any]) -> nn.Module:
    model, _info, _report = load_transformer(descriptor["path"], device="cpu", storage=storage_dtype(descriptor.get("weight_dtype", "auto")))
    return model
