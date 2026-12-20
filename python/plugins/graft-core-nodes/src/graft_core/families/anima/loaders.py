"""Model loader of the Anima DiT: rebuild the module from its descriptor (config from the file's shapes, built on the
meta device, weights assigned through components.quant so fp8 files stay fp8)."""

from __future__ import annotations

from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.families.anima.inspect import inspect_header, is_ignored
from graft_core.families.anima.network import AnimaDiT
from graft_core.family.descriptor import compute_dtype

LOADER = "graft_core.anima_dit"
STORAGE = {"auto": None, "bf16": torch.bfloat16, "fp8_e4m3fn": torch.float8_e4m3fn}


def build(path, *, storage: torch.dtype | None = None, compute: torch.dtype = torch.bfloat16, device: str = "cpu") -> tuple[AnimaDiT, Any]:
    from graft_core.components.quant import read_quant_state
    from graft_core.loading.quant import load_quantized
    from graft_core.loading.meta import empty_module
    from graft_core.loading.state_dict import read_header

    header, _meta = read_header(path)
    info = inspect_header(header)
    state = {k[len(info.prefix):]: v for k, v in read_quant_state(path, prefixes=[info.prefix] if info.prefix else None).items()
             if k.startswith(info.prefix)}
    ignored = [k for k in state if is_ignored(k)]
    if storage is None and compute == torch.float32 and info.storage in ("bf16", "fp16"):
        storage = torch.float32  # plain half-precision linears are widened so the whole network computes in float32
    model = empty_module(lambda: AnimaDiT(info.config))
    report = load_quantized(model, state, device=device, compute_dtype=compute, storage=storage, ignore_unexpected=ignored)
    return model.eval().requires_grad_(False), report


@g.model_loader(LOADER)
def load_dit(descriptor: dict[str, Any]) -> nn.Module:
    model, _report = build(descriptor["path"], storage=STORAGE[descriptor.get("weight_dtype", "auto")],
                           compute=compute_dtype(str(descriptor.get("compute_dtype", "auto"))))
    return model
