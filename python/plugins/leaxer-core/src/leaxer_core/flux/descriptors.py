"""Descriptors of the FLUX components the loader nodes return (node-catalog.md 4.3, 4.6): plain JSON that rebuilds
the module through its registered loader, plus the facts nodes read without loading anything (sampling block,
memory mode, encoder placement). Shared helpers (`component`, `handle`, identities) are the SDXL ones.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import leaxer as lx
import torch

from leaxer_core.flux.nf4 import BYTES_PER_WEIGHT
from leaxer_core.loading.state_dict import is_gguf, read_header
from leaxer_core.sdxl.descriptors import component, file_identity, handle

TRANSFORMER_LOADER = "leaxer_core.flux_transformer"
ENCODER_LOADER = "leaxer_core.flux_encoders"

WEIGHT_DTYPES = {"auto": None, "bf16": torch.bfloat16, "fp8_e4m3fn": torch.float8_e4m3fn, "fp8_e5m2": torch.float8_e5m2}
_SIZE = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "F8_E5M2": 1}


def storage_dtype(label: str) -> torch.dtype | None:
    """The torch dtype a `weight_dtype` / `t5_dtype` label asks the linears to be stored in (None: as the file)."""
    if label == "fp16":
        return torch.float16
    return WEIGHT_DTYPES[label]


def flow_sampling(variant: str) -> dict[str, Any]:
    """dev embeds distilled guidance and shifts with the image size; schnell has neither."""
    if variant == "dev":
        return {"kind": "flow", "guidance": True, "shift": {"mode": "dynamic", "base_shift": 0.5, "max_shift": 1.15}}
    return {"kind": "flow", "guidance": False, "shift": {"mode": "none"}}


def estimate_bytes(path: Path, storage: torch.dtype | None, *, nf4: bool = False) -> int:
    """Resident bytes of the weights as the loader will hold them (a header read, nothing is loaded)."""
    if is_gguf(path):
        return path.stat().st_size
    tensors, _ = read_header(path)
    total = 0.0
    for info in tensors.values():
        n = math.prod(info.shape)
        linear = len(info.shape) == 2
        size = _SIZE.get(info.dtype, 2)
        if linear and storage is not None:
            size = torch.empty(0, dtype=storage).element_size()
        total += n * (BYTES_PER_WEIGHT if nf4 and linear and n > 4_000_000 else size)
    return int(total)


def pair_identity(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


__all__ = ["ENCODER_LOADER", "TRANSFORMER_LOADER", "component", "estimate_bytes", "file_identity", "flow_sampling", "handle", "lx",
           "pair_identity", "storage_dtype"]
