"""The model loader of the Krea 2 transformer: build on meta with the file's sizes, convert diffusers names to the
original ones, assign through the quant interface (scaled fp8, int8 / ConvRot int8 and the other Q1 formats stay
quantised, GGUF stays GGUF)."""

from __future__ import annotations

from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.families.krea2.inspect import SKIPPED, FileInfo, inspect, network_name
from graft_core.families.krea2.network import Krea2Transformer

LOADER = "graft_core.krea2_transformer"
_STORAGE = {"auto": None, "bf16": torch.bfloat16, "fp8_e4m3fn": torch.float8_e4m3fn}


def convert(state: dict[str, Any], info: FileInfo) -> dict[str, Any]:
    """File keys -> network keys: prefix dropped, ComfyUI's attention hints dropped, diffusers names mapped to the
    original ones (a block's [6, D] modulation table flattened)."""
    out: dict[str, Any] = {}
    for key, value in state.items():
        if key.endswith(SKIPPED):
            continue
        name = network_name(key, info.prefix, info.layout)
        if info.layout == "diffusers" and name.startswith("blocks.") and name.endswith(".mod.lin"):
            value = value.reshape(-1)
        out[name] = value
    return out


def build(path: str, *, storage: str = "auto", compute_dtype: torch.dtype = torch.bfloat16, device: str = "cpu") -> nn.Module:
    from graft_core.components.quant import read_quant_state
    from graft_core.loading.quant import load_quantized
    from graft_core.loading.meta import empty_module

    info = inspect(path)
    model = empty_module(lambda: Krea2Transformer(info.config))
    state = convert(read_quant_state(path, prefixes=[info.prefix] if info.prefix else None), info)
    load_quantized(model, state, device=device, compute_dtype=compute_dtype, storage=_STORAGE[storage])
    return model.eval().requires_grad_(False)


@g.model_loader(LOADER)
def load_transformer(descriptor: dict[str, Any]) -> nn.Module:
    return build(descriptor["path"], storage=descriptor.get("weight_dtype", "auto"))
