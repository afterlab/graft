"""The model loader of the Wan DiT: built on meta with the file's sizes, the file's prefix dropped, assigned through the
quant interface (bf16 / fp16 as stored, legacy scaled fp8, comfy_quant mixed formats and the other Q1 formats stay
quantised, GGUF stays GGUF)."""

from __future__ import annotations

from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.families.wan.inspect import SCALE_MARKER, SKIPPED, FileInfo, inspect, network_name
from graft_core.families.wan.network import STORED, WanModel, float32_regions

LOADER = "graft_core.wan_dit"
_STORAGE = {"auto": None, "bf16": torch.bfloat16, "fp8_e4m3fn": torch.float8_e4m3fn}
_COMPUTE = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def convert(state: dict[str, Any], info: FileInfo) -> dict[str, Any]:
    """File keys -> network keys: the prefix, ComfyUI's attention hints and the scaled-fp8 marker dropped."""
    return {network_name(k, info.prefix): v for k, v in state.items()
            if not k.endswith(SKIPPED) and network_name(k, info.prefix) != SCALE_MARKER}


def build(path: str, *, storage: str = "auto", compute_dtype: torch.dtype = torch.bfloat16, device: str = "cpu") -> nn.Module:
    from graft_core.components.quant import read_quant_state
    from graft_core.loading.quant import load_quantized
    from graft_core.loading.meta import empty_module

    info = inspect(path)
    model = empty_module(lambda: WanModel(info.config))
    state = convert(read_quant_state(path, prefixes=[info.prefix] if info.prefix else None), info)
    load_quantized(model, state, device=device, compute_dtype=compute_dtype, storage=_STORAGE[storage], stored=STORED)
    float32_regions(model)
    model.compute_dtype = compute_dtype
    return model.eval().requires_grad_(False)


@g.model_loader(LOADER)
def load_dit(descriptor: dict[str, Any]) -> nn.Module:
    return build(descriptor["path"], storage=descriptor.get("weight_dtype", "auto"),
                 compute_dtype=_COMPUTE.get(str(descriptor.get("compute_dtype", "bf16")), torch.bfloat16))
