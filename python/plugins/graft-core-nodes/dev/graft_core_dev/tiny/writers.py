"""Writers for tiny weight files: safetensors, an fp8 e4m3fn copy, GGUF with Q8_0 linears, kohya and PEFT LoRAs, and
the quantised layouts `components.quant` reads (int8 / ConvRot, w4a8, w6a8, nvfp4, mxfp8, scaled fp8 new-style and
legacy, ConvRot W4A4)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import torch


def seeded(shapes: Mapping[str, tuple[int, ...]], seed: int, *, scale: float = 0.05) -> dict[str, torch.Tensor]:
    """Random float32 tensors for `shapes` from one seeded generator (in name order, so the same seed gives the same
    file); norms' weights are ones."""
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for name in sorted(shapes):
        shape = tuple(shapes[name])
        if name.endswith(".weight") and len(shape) == 1 and "norm" in name:
            out[name] = torch.ones(shape)
        else:
            out[name] = torch.randn(shape, generator=gen) * scale
    return out


def write_safetensors(path: Path, tensors: Mapping[str, torch.Tensor], *, dtype: torch.dtype | None = None,
                      metadata: dict[str, str] | None = None) -> Path:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: (v.to(dtype) if dtype is not None and v.is_floating_point() else v).contiguous() for k, v in tensors.items()},
              str(path), metadata=metadata or {})
    return path


def write_fp8(path: Path, tensors: Mapping[str, torch.Tensor], *, rest: torch.dtype = torch.bfloat16,
              metadata: dict[str, str] | None = None) -> Path:
    """Linear (2-D) weights as fp8 e4m3fn, everything else in `rest` (the usual fp8 checkpoint split)."""
    stored = {k: v.to(torch.float8_e4m3fn) if k.endswith(".weight") and v.ndim == 2 else v.to(rest) for k, v in tensors.items()}
    return write_safetensors(path, stored, metadata=metadata)


def write_gguf_q8_0(path: Path, tensors: Mapping[str, torch.Tensor], *, arch: str, name: str = "tiny") -> Path:
    """GGUF: Q8_0 blocks for 2-D weights whose rows are a multiple of 32, F32 for the rest."""
    import gguf

    path.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(path), arch=arch)
    w.add_name(name)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
    for key, t in tensors.items():
        arr = t.float().numpy()
        if key.endswith(".weight") and arr.ndim == 2 and arr.shape[1] % 32 == 0:
            w.add_tensor(key, gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            w.add_tensor(key, np.ascontiguousarray(arr, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def _pairs(targets: Mapping[str, tuple[int, int]], rank: int, seed: int) -> Iterable[tuple[str, torch.Tensor, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    for module in sorted(targets):
        out_f, in_f = targets[module]
        yield module, torch.randn(rank, in_f, generator=gen) * 0.1, torch.randn(out_f, rank, generator=gen) * 0.1


def write_kohya_lora(path: Path, targets: Mapping[str, tuple[int, int]], *, prefix: str = "lora_unet_", rank: int = 4,
                     alpha: float | None = None, seed: int = 0, underscore: bool = True) -> Path:
    """kohya layout: `<prefix><module with _>.lora_down.weight` [r, in], `.lora_up.weight` [out, r], `.alpha`."""
    out = {}
    for module, down, up in _pairs(targets, rank, seed):
        key = prefix + (module.replace(".", "_") if underscore else module)
        out[f"{key}.lora_down.weight"], out[f"{key}.lora_up.weight"] = down, up
        out[f"{key}.alpha"] = torch.tensor(float(alpha if alpha is not None else rank))
    return write_safetensors(path, out)


def write_peft_lora(path: Path, targets: Mapping[str, tuple[int, int]], *, prefix: str = "", rank: int = 4, seed: int = 0) -> Path:
    """PEFT / diffusers layout: `<prefix><module>.lora_A.weight` [r, in], `.lora_B.weight` [out, r]."""
    out = {}
    for module, down, up in _pairs(targets, rank, seed):
        out[f"{prefix}{module}.lora_A.weight"], out[f"{prefix}{module}.lora_B.weight"] = down, up
    return write_safetensors(path, out)


# -- quantised layouts --------------------------------------------------------------------------------------------

_FILE_FORMAT = {"int8": "int8_tensorwise", "w4a8": "asym_w4a8_int8", "w6a8": "w6a8_int8", "nvfp4": "nvfp4", "mxfp8": "mxfp8",
                "fp8_scaled": "float8_e4m3fn", "convrot_w4a4": "convrot_w4a4"}


def _quantise(fmt: str, w: torch.Tensor, convrot: int | None) -> dict[str, torch.Tensor]:
    from graft_core.components.quant.formats import (ConvRotW4A4Weight, Fp8ScaledWeight, Int8Weight, Mxfp8Weight, Nvfp4Weight,
                                                     WxA8Weight)

    if fmt == "int8":
        return Int8Weight.quantize(w, convrot=convrot)
    if fmt == "w4a8":
        return WxA8Weight.quantize(w, bits=4, group_size=16, convrot=convrot or 256)
    if fmt == "w6a8":
        return WxA8Weight.quantize(w, bits=6, group_size=32, convrot=convrot or 256)
    if fmt == "nvfp4":
        return Nvfp4Weight.quantize(w)
    if fmt == "mxfp8":
        return Mxfp8Weight.quantize(w)
    if fmt in ("fp8_scaled", "fp8_legacy"):
        return Fp8ScaledWeight.quantize(w)
    if fmt == "convrot_w4a4":
        return ConvRotW4A4Weight.quantize(w, convrot=convrot or 256)
    raise ValueError(f"no tiny writer for {fmt}")


def write_quantized(path: Path, tensors: Mapping[str, torch.Tensor], fmt: str, *, layers: Iterable[str] | None = None,
                    style: str = "comfy_quant", convrot: int | None = None, rest: torch.dtype = torch.bfloat16) -> Path:
    """`tensors` with the 2-D `<P>.weight` of every layer in `layers` (default: every 2-D weight) quantised to `fmt`
    (int8, w4a8, w6a8, nvfp4, mxfp8, fp8_scaled, fp8_legacy, convrot_w4a4). `style`: `comfy_quant` (a U8 JSON tensor per
    layer), `metadata` (`__metadata__._quantization_metadata`) or, for fp8_legacy, the `scaled_fp8` marker with
    `scale_weight`. Everything else is stored in `rest`."""
    import json

    chosen = set(layers) if layers is not None else {k[: -len(".weight")] for k, v in tensors.items()
                                                       if k.endswith(".weight") and v.ndim == 2}
    out: dict[str, torch.Tensor] = {}
    meta_layers: dict[str, dict] = {}
    for key, value in tensors.items():
        layer = key[: -len(".weight")] if key.endswith(".weight") else None
        if layer not in chosen:
            out[key] = value.to(rest) if value.is_floating_point() else value
            continue
        parts = _quantise(fmt, value, convrot)
        cfg: dict = {"format": _FILE_FORMAT.get(fmt, "float8_e4m3fn")}
        if fmt == "int8" and convrot:
            cfg.update(convrot=True, convrot_groupsize=convrot)
        if fmt == "fp8_legacy":
            out[f"{layer}.weight"], out[f"{layer}.scale_weight"] = parts["weight"], parts["weight_scale"].reshape(1)
            continue
        for suffix, t in parts.items():
            out[f"{layer}.{suffix}"] = t
        if style == "comfy_quant":
            out[f"{layer}.comfy_quant"] = torch.frombuffer(bytearray(json.dumps(cfg).encode()), dtype=torch.uint8)
        else:
            meta_layers[layer] = cfg
    if fmt == "fp8_legacy":
        out["scaled_fp8"] = torch.empty(0, dtype=torch.float8_e4m3fn)
    metadata = {"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": meta_layers})} if meta_layers else None
    return write_safetensors(path, out, metadata=metadata)
