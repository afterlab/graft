"""The quantised ACE Music V1 Flash language-model folders (`lm-int8`, `lm-int4`, `lm-fp8`, `lm-mxfp8`): compressed-tensors
checkpoints, whose `config.json` says how (`graft_core.components.quant.compressed` reads the layouts)."""

from __future__ import annotations

from typing import Any

from graft_core.components.quant import UnsupportedFormat


def scheme(config: dict[str, Any]) -> dict[str, Any] | None:
    """The single config group of a compressed-tensors folder, or None for a plain (bf16) folder."""
    qc = config.get("quantization_config")
    if not qc:
        return None
    if qc.get("quant_method") != "compressed-tensors":
        raise UnsupportedFormat(f"language model quantisation {qc.get('quant_method')!r} is not supported")
    groups = list((qc.get("config_groups") or {}).values())
    if len(groups) != 1:
        raise UnsupportedFormat("expected one compressed-tensors config group")
    w = groups[0].get("weights") or {}
    fmt = groups[0].get("format") or qc.get("format")
    return {"format": fmt, **w}


def precision(config: dict[str, Any]) -> str:
    s = scheme(config)
    if s is None:
        return "bf16"
    if s["format"] == "pack-quantized":
        return f"int{int(s['num_bits'])}"
    return {"float-quantized": "fp8", "mxfp8-quantized": "mxfp8"}.get(s["format"], s["format"])
