"""Model loader of the MOSS-Image DiT: rebuild the module from its descriptor (config from the file's shapes, built on the
meta device, weights assigned through components.quant so int8 / ConvRot and fp8 files keep their storage)."""

from __future__ import annotations

from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.families.moss.inspect import NotMoss, inspect_file, is_ignored
from graft_core.families.moss.network import MossDiT

LOADER = "graft_core.moss_dit"
STORAGE = {"auto": None, "bf16": torch.bfloat16, "fp8_e4m3fn": torch.float8_e4m3fn}
COMPUTE = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def compute_dtype(label: str) -> torch.dtype:
    """`auto`: bf16 where a CUDA device runs the model, float32 on a CPU-only worker."""
    if label == "auto":
        return torch.bfloat16 if torch.cuda.is_available() else torch.float32
    return COMPUTE[label]


def fuse_split(state: dict[str, Any]) -> dict[str, Any]:
    """Vendor names (`layers.N.proj.q/k/v.weight`) -> the fused `layers.N.proj.qkv.weight` (plain float tensors only)."""
    out = dict(state)
    for key in [k for k in state if k.endswith(".proj.q.weight")]:
        base = key[: -len(".q.weight")]
        parts = [out.pop(f"{base}.{p}.weight", None) for p in "qkv"]
        if any(p is None for p in parts):
            raise NotMoss(f"{base}: split attention weights are incomplete")
        if not all(isinstance(p, torch.Tensor) and type(p) is torch.Tensor and p.is_floating_point() for p in parts):
            raise NotMoss(f"{base}: quantised split q/k/v weights cannot be fused; use a file with fused proj.qkv")
        out[f"{base}.qkv.weight"] = torch.cat(parts, dim=0)
    return out


def build(path, *, storage: torch.dtype | None = None, compute: torch.dtype = torch.bfloat16, device: str = "cpu"):
    from graft_core.components.quant import read_quant_state
    from graft_core.loading.quant import load_quantized
    from graft_core.loading.meta import empty_module

    info = inspect_file(path)
    state = {k[len(info.prefix):]: v for k, v in read_quant_state(path, prefixes=[info.prefix] if info.prefix else None).items()
             if k.startswith(info.prefix)}
    if info.layout == "split":
        state = fuse_split(state)
    ignored = [k for k in state if is_ignored(k)]
    if storage is None and compute == torch.float32:
        storage = torch.float32  # plain half-precision linears are widened so the whole network computes in float32
    model = empty_module(lambda: MossDiT(info.config))
    report = load_quantized(model, state, device=device, compute_dtype=compute, storage=storage, ignore_unexpected=ignored)
    return model.eval().requires_grad_(False), info, report


@g.model_loader(LOADER)
def load_dit(descriptor: dict[str, Any]) -> nn.Module:
    model, _info, _report = build(descriptor["path"], storage=STORAGE[descriptor.get("weight_dtype", "auto")],
                                  compute=compute_dtype(str(descriptor.get("compute_dtype", "auto"))))
    return model
