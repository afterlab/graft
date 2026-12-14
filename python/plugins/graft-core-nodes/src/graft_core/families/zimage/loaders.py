"""The model loader of the Z-Image DiT: rebuild the network from its descriptor (CPU; the model manager places it)."""

from __future__ import annotations

from typing import Any

import graft as g
import torch
from torch import nn

LOADER = "graft_core.zimage_dit"
STORAGE = {"auto": None, "bf16": torch.bfloat16, "fp8_e4m3fn": torch.float8_e4m3fn}


@g.model_loader(LOADER)
def load_dit(descriptor: dict[str, Any]) -> nn.Module:
    from graft_core.families.zimage.checkpoint import load_network

    model, _info, _report = load_network(descriptor["path"], device="cpu", storage=STORAGE[descriptor.get("weight_dtype", "auto")])
    return model
