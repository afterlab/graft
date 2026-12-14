"""Quantised weights: the interface every family loader writes against (docs/contracts/families.md, "Quantised
weights"). Owner after C0: the QNT lane, which replaces the delegating stub below with the real formats.

Until then `read_quant_state` and `load_quantized` delegate to today's fp8 / GGUF loading (`loading.quant`,
`loading.gguf`), and `detect_scheme` knows the plain dtypes, fp8 and GGUF types only: a file whose format needs the
quant lane (`comfy_quant`, `weight_scale` / `scale_weight` scales, int8 / uint8 weights) raises `UnsupportedFormat`
naming the format, so a family can write its loader now and get a clean error.

Interop rule: a `QuantWeight` is never merged by LoRA; LoRA takes the side path (`loras.apply`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import nn

FORMATS = ("bf16", "fp16", "fp32", "fp8_e4m3fn", "fp8_e5m2", "fp8_scaled", "fp8_scaled_hq", "int8_rowwise", "int8_convrot", "w3a8",
           "w4a8", "w5a8", "w6a8", "convrot_w4a4", "nvfp4", "mxfp8", "gguf:<ggml type>", "nf4", "svdq_int4")

_PLAIN = {"BF16": "bf16", "F16": "fp16", "F32": "fp32", "F8_E4M3": "fp8_e4m3fn", "F8_E5M2": "fp8_e5m2"}
_SCALE_SUFFIXES = (".weight_scale", ".scale_weight", ".input_scale", ".comfy_quant")


class UnsupportedFormat(ValueError):
    """The file's quantisation format is not implemented (yet)."""


@dataclass(frozen=True)
class QuantSpec:
    fmt: str
    group_size: int | None = None
    convrot: int | None = None  # rotation group (256, 1024)
    bits: int | None = None
    codebook: bool = False
    full_precision_mm: bool = False
    input_scale: bool = False
    awq: bool = False
    source: str = ""  # "comfy_quant" | "_quantization_metadata" | "scaled_fp8" | "gguf" | "dtype"


class QuantWeight(Protocol):
    """Plain-buffer module state, never a tensor subclass (offload hooks and torch.compile must work)."""

    spec: QuantSpec
    shape: tuple[int, ...]

    def dense(self, dtype: torch.dtype, device: Any = None) -> torch.Tensor: ...

    def nbytes(self) -> int: ...


class QuantLinear(nn.Module):
    """Holds format buffers, bias, compute dtype and LoRA side branches (QNT implements)."""


class QuantEmbedding(nn.Module):
    """int8 embed_tokens (QNT implements)."""


class QuantExperts(nn.Module):
    """3-D MoE weights (QNT implements)."""


_formats: dict[str, tuple[Callable[..., Any], type]] = {}


def register_format(fmt: str, detector: Callable[[dict, dict], dict[str, QuantSpec] | None], weight_cls: type) -> None:
    """Packs add formats: `detector(header, meta)` returns specs for the tensors it claims, or None."""
    _formats[fmt] = (detector, weight_cls)


def detect_scheme(header: Mapping[str, Any], meta: Mapping[str, Any] | None = None) -> dict[str, QuantSpec]:
    """Tensor name -> QuantSpec from a header (`state_dict.read_header` TensorInfo values, or GGUF `(type, shape)` pairs).
    Registered formats are asked first; then plain dtypes, fp8 and GGUF types. Unknown formats raise UnsupportedFormat."""
    meta = dict(meta or {})
    for fmt, (detector, _cls) in _formats.items():
        found = detector(dict(header), meta)
        if found:
            return found
    if "_quantization_metadata" in meta:
        raise UnsupportedFormat("the file carries _quantization_metadata (quantised formats land with the quant lane)")
    out: dict[str, QuantSpec] = {}
    for name, info in header.items():
        if name.endswith(_SCALE_SUFFIXES):
            raise UnsupportedFormat(f"{name}: scaled quantised weights ({name.rsplit('.', 1)[-1]}) are not supported yet")
        dtype = getattr(info, "dtype", None)
        if dtype is None and isinstance(info, (tuple, list)) and info:  # GGUF (type name, shape)
            gtype = str(info[0])
            out[name] = QuantSpec(_PLAIN.get(gtype, f"gguf:{gtype}"), source="gguf")
            continue
        if dtype in ("I8", "U8") and name.endswith(".weight"):
            raise UnsupportedFormat(f"{name}: {dtype} weights (int8 formats land with the quant lane)")
        if dtype in _PLAIN:
            out[name] = QuantSpec(_PLAIN[dtype], source="dtype")
    return out


def read_quant_state(path: str | Path, *, prefixes: Iterable[str] | None = None) -> dict[str, Any]:
    """The file's tensors as today's loaders read them (fp8 as fp8, GGUF quantised tensors kept quantised)."""
    from graft_core.loading.state_dict import open_state_dict

    return dict(open_state_dict(path, prefixes=list(prefixes) if prefixes is not None else None))


def load_quantized(module: nn.Module, state: Mapping[str, Any], *, device: str | torch.device, compute_dtype: torch.dtype,
                   storage: torch.dtype | None = None, keep: Iterable[str] = ()):
    """Swap linears by storage format and assign the state (today's `loading.quant.load_quantized`); `keep` names
    unexpected keys to ignore. Returns the QuantReport."""
    from graft_core.loading.quant import load_quantized as _load

    return _load(module, state, device=device, compute_dtype=compute_dtype, ignore_unexpected=keep, storage=storage)


__all__ = ["FORMATS", "QuantEmbedding", "QuantExperts", "QuantLinear", "QuantSpec", "QuantWeight", "UnsupportedFormat", "detect_scheme",
           "load_quantized", "read_quant_state", "register_format"]
