"""The model loader of the Qwen-Image 2.1 transformer: build on meta with the file's sizes, convert the keys, assign
through the quant interface (int8 / ConvRot int8, scaled fp8 and the other Q1 formats stay quantised, GGUF stays GGUF)."""

from __future__ import annotations

from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.families.qwen_image21.inspect import SKIPPED, FileInfo, inspect, network_name
from graft_core.families.qwen_image21.network import QwenImage21Transformer

LOADER = "graft_core.qwen_image21_transformer"
_STORAGE = {"auto": None, "bf16": torch.bfloat16, "fp8_e4m3fn": torch.float8_e4m3fn}


def convert(state: dict[str, Any], info: FileInfo) -> dict[str, Any]:
    """File keys -> network keys: prefix dropped, ComfyUI's attention hints dropped, diffusers' split SwiGLU fused into
    `img_mlp.gate_up` (gate rows first)."""
    out: dict[str, Any] = {}
    for key, value in state.items():
        if key.endswith(SKIPPED):
            continue
        out[network_name(key, info.prefix)] = value
    if info.layout == "diffusers":
        for key in [k for k in out if k.endswith(".img_mlp.gate_layer.weight")]:
            up_key = key.replace(".gate_layer.", ".proj.")
            gate, up = out.pop(key), out.pop(up_key)
            if type(gate) is not torch.Tensor or type(up) is not torch.Tensor:
                raise g.Unsupported("a diffusers-layout Qwen-Image 2.1 file with quantised feed-forward weights cannot be fused; "
                                    "use the single-file release (fused img_mlp.gate_up)")
            out[key.replace(".gate_layer.", ".gate_up.")] = torch.cat([gate, up], dim=0)
    return out


def build(path: str, *, storage: str = "auto", compute_dtype: torch.dtype = torch.bfloat16, device: str = "cpu") -> nn.Module:
    from graft_core.components.quant import read_quant_state
    from graft_core.loading.quant import load_quantized
    from graft_core.loading.meta import empty_module

    info = inspect(path)
    model = empty_module(lambda: QwenImage21Transformer(info.config))
    state = convert(read_quant_state(path, prefixes=[info.prefix] if info.prefix else None), info)
    load_quantized(model, state, device=device, compute_dtype=compute_dtype, storage=_STORAGE[storage])
    return model.eval().requires_grad_(False)


@g.model_loader(LOADER)
def load_transformer(descriptor: dict[str, Any]) -> nn.Module:
    return build(descriptor["path"], storage=descriptor.get("weight_dtype", "auto"))
