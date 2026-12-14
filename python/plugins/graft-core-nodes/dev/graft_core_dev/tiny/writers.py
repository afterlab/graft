"""Writers for tiny weight files: safetensors, an fp8 e4m3fn copy, GGUF with Q8_0 linears, kohya and PEFT LoRAs."""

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
