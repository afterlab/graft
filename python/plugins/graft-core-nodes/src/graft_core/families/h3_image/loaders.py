"""The model loader of the MiniMax H3-Image transformer: built on meta with the file's sizes, the float32 parts (patch
projection, output heads, timestep table) placed in float32, everything else through the quant interface (w4a8 / int8 /
fp8 and the other Q1 formats stay quantised, GGUF stays GGUF); the output heads' layout is read from their norms."""

from __future__ import annotations

from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.families.h3_image.inspect import inspect
from graft_core.families.minimax_dit.network import SKIPPED, MiniMaxDiT, head_layout, place_fp32

LOADER = "graft_core.h3_image_transformer"
_STORAGE = {"auto": None, "bf16": torch.bfloat16, "fp8_e4m3fn": torch.float8_e4m3fn}


def build(path: str, *, storage: str = "auto", compute_dtype: torch.dtype = torch.bfloat16, device: str = "cpu") -> nn.Module:
    from graft_core.components.quant import read_quant_state
    from graft_core.loading.quant import load_quantized
    from graft_core.loading.meta import empty_module

    info = inspect(path)
    model = empty_module(lambda: MiniMaxDiT(info.config))
    state = read_quant_state(path, prefixes=[info.prefix] if info.prefix else None)
    state = {k[len(info.prefix):]: v for k, v in state.items() if k.startswith(info.prefix) and not k.endswith(SKIPPED)}
    load_quantized(model, state, device=device, compute_dtype=compute_dtype, storage=_STORAGE[storage])
    place_fp32(model, state, device)  # float32 parts back in float32 (module docstring)
    model.head_layout = head_layout(model.final_layer.video_out.weight, info.config.patch_dim)
    model.compute_dtype = compute_dtype
    model.sigmas = info.sigmas
    return model.eval().requires_grad_(False)


@g.model_loader(LOADER)
def load_transformer(descriptor: dict[str, Any]) -> nn.Module:
    return build(descriptor["path"], storage=descriptor.get("weight_dtype", "auto"))
