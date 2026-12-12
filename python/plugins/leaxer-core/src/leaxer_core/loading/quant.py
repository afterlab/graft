"""Modules whose linear weights keep a low-precision or quantised storage format.

`load_quantized` builds on a meta-initialised module: every `nn.Linear` whose file weight is a GGUF
block tensor becomes diffusers' `GGUFLinear` (dequantised per call), every one whose weight is stored in
another dtype than the compute dtype (fp8 e4m3fn / e5m2, fp16 under fp32 compute, ...) becomes a
`CastLinear` (cast per call), and every other tensor (norm scales, biases, embeddings, relative position
biases) is upcast or dequantised once to the compute dtype. So fp8 and GGUF weights are never
expanded in memory, while norms and biases stored in fp8 still compute in bf16.

Storage stays exactly what the file holds: nothing is re-quantised here.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from leaxer_core.loading.gguf import dequantize, is_quantized, quant_name
from leaxer_core.loading.meta import LoadError, assign_weights


class CastLinear(nn.Linear):
    """`nn.Linear` whose parameters keep their storage dtype and are cast to `compute_dtype` per call."""

    def __init__(self, in_features: int, out_features: int, bias: bool, compute_dtype: torch.dtype):
        super().__init__(in_features, out_features, bias, device="meta")
        self.compute_dtype = compute_dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(self.compute_dtype)
        bias = None if self.bias is None else self.bias.to(self.compute_dtype)
        return F.linear(x.to(self.compute_dtype), weight, bias)


@dataclass
class QuantReport:
    """What `load_quantized` did: linear kinds, storage formats, tensors assigned and left unfilled."""

    linears: Counter = field(default_factory=Counter)  # "gguf" / "cast" / "plain"
    storage: Counter = field(default_factory=Counter)  # storage format of linear weights
    assigned: int = 0
    unfilled: list[str] = field(default_factory=list)
    ignored: list[str] = field(default_factory=list)

    def summary(self) -> str:
        kinds = ", ".join(f"{k} {v}" for k, v in sorted(self.linears.items()))
        stores = ", ".join(f"{k} {v}" for k, v in sorted(self.storage.items()))
        return f"linears: {kinds}; weight storage: {stores}; tensors assigned {self.assigned}; unfilled {len(self.unfilled)}"


def _swap_linears(module: nn.Module, state: Mapping[str, torch.Tensor], compute_dtype: torch.dtype, report: QuantReport):
    """Replace linears in place; returns the weight keys that must keep their storage format."""
    from accelerate import init_empty_weights
    from diffusers.quantizers.gguf.utils import GGUFLinear

    keep: set[str] = set()
    for name, child in list(module.named_modules()):
        if type(child) is not nn.Linear:
            continue
        key = f"{name}.weight"
        weight = state.get(key)
        if weight is None:
            continue
        has_bias = child.bias is not None
        if is_quantized(weight):
            with init_empty_weights():
                new = GGUFLinear(child.in_features, child.out_features, has_bias, compute_dtype=compute_dtype)
            kind = "gguf"
        elif weight.dtype != compute_dtype:
            new = CastLinear(child.in_features, child.out_features, has_bias, compute_dtype)
            kind = "cast"
        else:
            report.linears["plain"] += 1
            report.storage[quant_name(weight)] += 1
            continue
        new.requires_grad_(False)
        parent_name, _, leaf = name.rpartition(".")
        setattr(module.get_submodule(parent_name) if parent_name else module, leaf, new)
        keep.add(key)
        report.linears[kind] += 1
        report.storage[quant_name(weight)] += 1
    return keep


def load_quantized(
    module: nn.Module,
    state: Mapping[str, torch.Tensor],
    *,
    device: str | torch.device,
    compute_dtype: torch.dtype,
    ignore_unexpected: Iterable[str] = (),
    storage: torch.dtype | None = None,
) -> QuantReport:
    """Swap linears by storage format, cast the remaining tensors and assign everything to `module`.

    `storage` re-types the plain floating weights of linears first (fp8 from bf16, bf16 from fp8, ...); GGUF
    blocks, norms, biases and embeddings are left alone.

    Raises `LoadError` listing every unexpected key and every parameter left on the meta device.
    """
    report = QuantReport()
    if storage is not None:
        state = retype_linears(module, state, storage)
    keep = _swap_linears(module, state, compute_dtype, report)
    gguf_keys = {k for k in keep if is_quantized(state[k])}
    for key in sorted(gguf_keys):
        parent, _, leaf = key.rpartition(".")
        setattr(module.get_submodule(parent), leaf, state[key].to(device))
    rest = {}
    for key, tensor in state.items():
        if key in gguf_keys:
            continue
        if key in keep or not (tensor.is_floating_point() or is_quantized(tensor)):
            rest[key] = tensor
        else:
            rest[key] = dequantize(tensor, compute_dtype)
    loaded = assign_weights(
        module, rest, device=device, allow_missing=tuple(gguf_keys), ignore_unexpected=tuple(ignore_unexpected)
    )
    report.assigned = loaded.loaded + len(gguf_keys)
    report.ignored = loaded.ignored
    report.unfilled = meta_parameters(module)
    if report.unfilled:
        raise LoadError(f"{type(module).__name__}: {len(report.unfilled)} parameters left unfilled: {report.unfilled[:20]}")
    return report


def retype_linears(module: nn.Module, state: Mapping[str, torch.Tensor], dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """`state` with the plain floating weight of every `nn.Linear` of `module` cast to `dtype`."""
    out = dict(state)
    for name, child in module.named_modules():
        key = f"{name}.weight"
        weight = out.get(key)
        if type(child) is nn.Linear and weight is not None and weight.is_floating_point() and not is_quantized(weight):
            out[key] = weight.to(dtype)
    return out


def meta_parameters(module: nn.Module) -> list[str]:
    """Names of parameters and buffers still on the meta device."""
    names = [n for n, p in module.named_parameters() if p.is_meta]
    names += [n for n, b in module.named_buffers() if b is not None and b.is_meta]
    return names


def weight_bytes(module: nn.Module) -> int:
    """Bytes held by the module's parameters and buffers in their storage format."""
    seen: set[int] = set()
    total = 0
    for t in [*module.parameters(), *module.buffers()]:
        if t is None or t.is_meta or id(t) in seen:
            continue
        seen.add(id(t))
        total += t.numel() * t.element_size()
    return total
