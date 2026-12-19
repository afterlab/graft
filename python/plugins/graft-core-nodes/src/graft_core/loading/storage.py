"""How weights are stored: the dtype a loader's `weight_dtype` choice asks for, and the bytes the weights of a file take then."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from graft_core.loading.state_dict import is_gguf, read_header

WEIGHT_DTYPES: dict[str, torch.dtype | None] = {
    "auto": None, "bf16": torch.bfloat16, "fp16": torch.float16, "fp8_e4m3fn": torch.float8_e4m3fn, "fp8_e5m2": torch.float8_e5m2}
_SIZE = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "F8_E5M2": 1}


def storage_dtype(label: str) -> torch.dtype | None:
    """The dtype a `weight_dtype` choice (`auto`, `bf16`, `fp16`, `fp8_e4m3fn`, `fp8_e5m2`) stores the linear weights in; None
    for `auto`: as the file holds them."""
    if label not in WEIGHT_DTYPES:
        raise ValueError(f"a weight dtype is one of {', '.join(WEIGHT_DTYPES)}, not {label!r}")
    return WEIGHT_DTYPES[label]


def estimate_bytes(path: Path, storage: torch.dtype | None, *, nf4: bool = False) -> int:
    """Resident bytes of the weights as the loader will hold them (a header read, nothing is loaded). `storage`: the dtype the
    linears are re-stored in (`storage_dtype`); `nf4`: the large ones become NF4."""
    if is_gguf(path):
        return path.stat().st_size
    from graft_core.flux.nf4 import BYTES_PER_WEIGHT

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
