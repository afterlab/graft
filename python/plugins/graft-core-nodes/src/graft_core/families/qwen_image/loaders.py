"""The model loader of the Qwen-Image transformer: build on meta with the file's sizes, drop the file's prefix, assign
through the quant interface (scaled fp8, comfy_quant mixed fp8 and the other Q1 formats stay quantised, GGUF stays
GGUF)."""

from __future__ import annotations

from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.families.qwen_image.inspect import SKIPPED, FileInfo, inspect, network_name
from graft_core.families.qwen_image.network import QwenImageTransformer

LOADER = "graft_core.qwen_image_transformer"
_STORAGE = {"auto": None, "bf16": torch.bfloat16, "fp8_e4m3fn": torch.float8_e4m3fn}


def convert(state: dict[str, Any], info: FileInfo) -> dict[str, Any]:
    """File keys -> network keys: the prefix and ComfyUI's attention hints dropped (the names are diffusers')."""
    return {network_name(k, info.prefix): v for k, v in state.items() if not k.endswith(SKIPPED)}


def build(path: str, *, storage: str = "auto", compute_dtype: torch.dtype = torch.bfloat16, device: str = "cpu",
          zero_cond_t: bool = False) -> nn.Module:
    """`zero_cond_t`: Edit 2511's reference modulation at t = 0 (the weights do not say; the variant does)."""
    from dataclasses import replace

    from graft_core.components.quant import read_quant_state
    from graft_core.loading.quant import load_quantized
    from graft_core.loading.meta import empty_module

    info = inspect(path)
    cfg = replace(info.config, zero_cond_t=bool(zero_cond_t))  # the variant decides (a 2511 marker only sets auto's choice)
    model = empty_module(lambda: QwenImageTransformer(cfg))
    state = convert(read_quant_state(path, prefixes=[info.prefix] if info.prefix else None), info)
    load_quantized(model, state, device=device, compute_dtype=compute_dtype, storage=_STORAGE[storage])
    return model.eval().requires_grad_(False)


@g.model_loader(LOADER)
def load_transformer(descriptor: dict[str, Any]) -> nn.Module:
    return build(descriptor["path"], storage=descriptor.get("weight_dtype", "auto"), zero_cond_t=bool(descriptor.get("zero_cond_t")))
