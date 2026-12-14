"""Model loader of the LTX-2.5 transformer: rebuild the module from its descriptor (python-sdk.md section 4)."""

from __future__ import annotations

from typing import Any

import graft as g
from torch import nn

from graft_core.flux.descriptors import storage_dtype

from graft_ltx.dit.network import load_transformer

LOADER = "graft_ltx.transformer"


@g.model_loader(LOADER)
def load_ltx_transformer(descriptor: dict[str, Any]) -> nn.Module:
    model, _info, _report = load_transformer(descriptor["path"], device="cpu", storage=storage_dtype(descriptor.get("weight_dtype", "auto")))
    return model
