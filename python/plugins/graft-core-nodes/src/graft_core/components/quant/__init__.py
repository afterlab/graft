"""Quantised weights: the interface every family loader writes against (docs/contracts/families.md, "Quantised
weights"), implemented by the QNT lane.

- `detect_scheme(header, meta, configs=)` names each layer's format (detect.py for the order and the file layouts).
- `read_quant_state(path)` reads a file: plain tensors as tensors, each quantised layer `P` as one `QuantWeight`
  under `P.weight` (buffers named like the file's components; 3-D expert weights as `QuantExperts`). GGUF files keep
  today's representation (diffusers `GGUFParameter`).
- `load_quantized(module, state, ...)` swaps `nn.Linear` → `QuantLinear`, `nn.Embedding` → `QuantEmbedding`
  (host-RAM table unless tied), fp8 → `CastLinear`, GGUF → `GGUFLinear`, and dequantises everything else once.
- Shared writer helpers: `quantize_fp8_scaled` (per-tensor scaled fp8), `stochastic_downcast` (seeded stochastic
  rounding into fp8 / bf16 / fp16), `key_seed`.

Formats are implemented from the format maths and the tensor layouts in real file headers (formats/*.py). Interop rule:
a `QuantWeight` is never merged by LoRA; LoRA takes the side path (`loras.apply`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from graft_core.components.quant.detect import (LEGACY_MARKER, SKIPPED_SUFFIXES, detect_scheme, layer_components,
                                                quantization_layers, read_layer_configs, register_detector)
from graft_core.components.quant.embedding import QuantEmbedding
from graft_core.components.quant.experts import QuantExperts
from graft_core.components.quant.formats import WEIGHT_CLASSES
from graft_core.components.quant.formats.float import key_seed, nearest_downcast, stochastic_downcast
from graft_core.components.quant.formats.fp8_scaled import fp8_scale, quantize_fp8_scaled
from graft_core.components.quant.formats.int8 import hadamard, rotate
from graft_core.components.quant.linear import QuantLinear, QuantMarker
from graft_core.components.quant.spec import (FORMATS, QuantBuffers, QuantSpec, QuantWeight, UnsupportedFormat,
                                              is_quant_weight)


def register_format(fmt: str, detector, weight_cls: type) -> None:
    """Packs add formats: `detector(header, meta)` returns specs for the tensors it claims (or None); `weight_cls` is a
    `QuantBuffers` subclass built from the layer's component tensors."""
    register_detector(fmt, detector)
    WEIGHT_CLASSES[fmt] = weight_cls


def build_weight(spec: QuantSpec, tensors: Mapping[str, torch.Tensor], options: Mapping[str, Any] | None = None):
    """One layer's QuantWeight from its component tensors (suffix -> tensor); 3-D weights become `QuantExperts`."""
    cls = WEIGHT_CLASSES.get(spec.fmt)
    if cls is None:
        raise UnsupportedFormat(f"{spec.fmt}: no weight class (svdq_int4 needs the nunchaku adapter, not in core)")
    w = tensors["weight"]
    if w.dim() == 3:
        e = w.shape[0]
        first = {s: (t[0] if t.dim() and t.shape[0] == e else t) for s, t in tensors.items()}
        n, k = cls.logical_shape(first, spec)
        experts = QuantExperts.from_stacked(cls, spec, tensors, (e, n, k), torch.bfloat16)
        for x in experts.experts:
            x.configure(options or {})
        return experts
    if w.dim() != 2:
        raise UnsupportedFormat(f"{spec.fmt}: {w.dim()}-D quantised weights are not supported")
    out = cls(spec, cls.logical_shape(tensors, spec), tensors)
    out.configure(options or {})
    return out


def read_quant_state(path: str | Path, *, prefixes: Iterable[str] | None = None) -> dict[str, Any]:
    """The file's tensors: quantised layers as QuantWeight objects under `P.weight`, the rest as tensors (fp8 stays
    fp8; GGUF blocks stay quantised)."""
    from safetensors import safe_open

    from graft_core.loading.state_dict import is_gguf, open_state_dict, read_header

    path = Path(path)
    wanted = tuple(prefixes) if prefixes is not None else None
    if is_gguf(path):
        return dict(open_state_dict(path, prefixes=list(wanted) if wanted is not None else None))
    header, meta = read_header(path)
    configs = read_layer_configs(path)[0] if any(k.endswith(SKIPPED_SUFFIXES) for k in header) else {}
    specs = detect_scheme(header, meta, configs=configs)
    qmeta = quantization_layers(meta)
    quant = {k: s for k, s in specs.items() if s.fmt in WEIGHT_CLASSES or s.fmt == "svdq_int4"}
    parts = {k: layer_components(header, k) for k in quant}
    owned = {n for comps in parts.values() for n in comps.values()}
    out: dict[str, Any] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for key in f.keys():
            if (wanted is not None and not key.startswith(wanted)) or key in owned or key.endswith(SKIPPED_SUFFIXES) \
                    or key == LEGACY_MARKER:
                continue
            out[key] = f.get_tensor(key)
        for key, spec in quant.items():
            if wanted is not None and not key.startswith(wanted):
                continue
            layer = key.rpartition(".")[0]
            tensors = {s: f.get_tensor(n) for s, n in parts[key].items()}
            out[key] = build_weight(spec, tensors, configs.get(layer) or qmeta.get(layer) or {})
    return out


def load_quantized(module: nn.Module, state: Mapping[str, Any], *, device: str | torch.device, compute_dtype: torch.dtype,
                   storage: torch.dtype | None = None, keep: Iterable[str] = (), stored: tuple[str, ...] = ()):
    """Swap linears and embeddings by storage format and assign the state (`loading.quant.load_quantized`); `keep`
    names unexpected keys to ignore, `stored` the endings of plain tensors that keep the file's dtype. Returns the QuantReport."""
    from graft_core.loading.quant import load_quantized as _load

    return _load(module, state, device=device, compute_dtype=compute_dtype, ignore_unexpected=keep, storage=storage,
                 stored=stored)


__all__ = ["FORMATS", "QuantBuffers", "QuantEmbedding", "QuantExperts", "QuantLinear", "QuantMarker", "QuantSpec", "QuantWeight",
           "UnsupportedFormat", "build_weight", "detect_scheme", "fp8_scale", "hadamard", "is_quant_weight", "key_seed",
           "layer_components", "load_quantized", "nearest_downcast", "quantize_fp8_scaled", "read_layer_configs",
           "read_quant_state", "register_format", "rotate", "stochastic_downcast"]
