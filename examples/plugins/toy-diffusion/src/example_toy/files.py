"""Reading toy weight files: safetensors (any float storage) and GGUF (F32 / F16 tensors and Q8_0 blocks).

Weights are read memory-mapped (safetensors `safe_open`, the GGUF reader's numpy memmap), so a rebuild after the
model manager dropped the module to its `mmap` tier is cheap.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import graft as lx
import torch

from example_toy.model import Q8_BLOCK, StoredLinear, ToyDenoiser

LINEARS = ("in", "mid", "out")
REQUIRED = ["smooth.weight", *(f"mix.{n}.{p}" for n in LINEARS for p in ("weight", "bias"))]


@dataclass
class FileInfo:
    format: str  # safetensors | gguf
    storage: str  # dtype of the linear weights: bf16, fp16, fp32, fp8_e4m3fn, Q8_0, ...
    hidden: int
    nbytes: int


def file_format(path: Path) -> str:
    with open(path, "rb") as f:
        return "gguf" if f.read(4) == b"GGUF" else "safetensors"


def inspect(path: Path) -> FileInfo:
    """Header facts without loading weights; raises ModelLoadError for a file that is not a toy denoiser."""
    fmt = file_format(path)
    if fmt == "gguf":
        from gguf import GGUFReader

        r = GGUFReader(str(path))
        tensors = {t.name: (t.tensor_type.name, tuple(int(d) for d in reversed(t.shape))) for t in r.tensors}
    else:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt") as f:
            tensors = {k: (str(f.get_slice(k).get_dtype()), tuple(f.get_slice(k).get_shape())) for k in f.keys()}
    missing = [k for k in REQUIRED if k not in tensors]
    if missing:
        raise lx.ModelLoadError(f"{path.name}: not a toy denoiser file (missing {', '.join(missing)})")
    raw = tensors["mix.mid.weight"][0].lower()
    storage = {"bf16": "bf16", "f16": "fp16", "f32": "fp32", "f8_e4m3": "fp8_e4m3fn", "f8_e5m2": "fp8_e5m2", "q8_0": "Q8_0"}.get(raw, raw)
    return FileInfo(fmt, storage, tensors["mix.out.weight"][1][1], path.stat().st_size)


def load(path: Path) -> ToyDenoiser:
    """The module on the CPU, linear weights in their file storage."""
    if file_format(path) == "gguf":
        return _load_gguf(path)
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        t = {k: f.get_tensor(k) for k in REQUIRED}
    mix = {n: StoredLinear(t[f"mix.{n}.weight"], t[f"mix.{n}.bias"]) for n in LINEARS}
    return ToyDenoiser(t["smooth.weight"], mix)


def _load_gguf(path: Path) -> ToyDenoiser:
    from gguf import GGMLQuantizationType, GGUFReader

    tensors = {t.name: t for t in GGUFReader(str(path)).tensors}

    def plain(name: str) -> torch.Tensor:
        t = tensors[name]
        return torch.from_numpy(t.data.copy()).reshape(tuple(int(d) for d in reversed(t.shape))).float()

    mix = {}
    for n in LINEARS:
        w = tensors[f"mix.{n}.weight"]
        if w.tensor_type == GGMLQuantizationType.Q8_0:
            rows, cols = (int(d) for d in reversed(w.shape))
            if cols % Q8_BLOCK:
                raise lx.ModelLoadError(f"{path.name}: mix.{n}.weight has {cols} columns, not a multiple of {Q8_BLOCK}")
            raw = torch.from_numpy(w.data.copy()).view(torch.uint8).reshape(rows, -1)
            mix[n] = StoredLinear(raw, plain(f"mix.{n}.bias"), q8_shape=(rows, cols))
        elif w.tensor_type in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
            mix[n] = StoredLinear(plain(f"mix.{n}.weight"), plain(f"mix.{n}.bias"))
        else:
            raise lx.Unsupported(f"{path.name}: mix.{n}.weight is {w.tensor_type.name}; this loader reads F32, F16 and Q8_0")
    return ToyDenoiser(plain("smooth.weight"), mix)


def read_lora(path: Path) -> tuple[torch.Tensor, torch.Tensor, float]:
    """(down [r, hidden], up [3, r], alpha / r) of a toy LoRA file."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        keys = set(f.keys())
        if not {"mix.out.lora_down.weight", "mix.out.lora_up.weight"} <= keys:
            raise lx.ModelLoadError(f"{path.name}: not a toy LoRA (needs mix.out.lora_down.weight and mix.out.lora_up.weight)")
        down = f.get_tensor("mix.out.lora_down.weight").float()
        up = f.get_tensor("mix.out.lora_up.weight").float()
        alpha = float(f.get_tensor("mix.out.alpha").item()) if "mix.out.alpha" in keys else float(down.shape[0])
    return down, up, alpha / down.shape[0]
