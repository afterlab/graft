"""Read a weights file once and split it by key prefix.

`read_header` parses only the safetensors JSON header (no tensor data, no torch), which is what model
detection and key-map tracing need. `open_state_dict` reads the tensors in one pass through a
memory-mapped `safe_open` handle, optionally casting floating tensors and moving them to a device
tensor by tensor so the CPU never holds two copies of a large checkpoint.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

# A safetensors header larger than this is treated as corrupt rather than read into memory.
_MAX_HEADER_BYTES = 256 * 1024 * 1024


class WeightsFormatError(ValueError):
    """The file is not a readable weights file of a supported format."""


@dataclass(frozen=True)
class TensorInfo:
    dtype: str
    shape: tuple[int, ...]


def read_header(path: str | Path) -> tuple[dict[str, TensorInfo], dict[str, str]]:
    """Tensor names with dtype/shape, and the free-form metadata, of a safetensors file."""
    path = Path(path)
    _require_safetensors(path)
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise WeightsFormatError(f"{path.name}: too short for a safetensors header")
        (size,) = struct.unpack("<Q", raw_len)
        if size > _MAX_HEADER_BYTES:
            raise WeightsFormatError(f"{path.name}: header of {size} bytes is not plausible")
        header = json.loads(f.read(size))
    meta = header.pop("__metadata__", None) or {}
    tensors = {k: TensorInfo(v["dtype"], tuple(v["shape"])) for k, v in header.items()}
    return tensors, meta


def open_state_dict(
    path: str | Path,
    *,
    prefixes: Iterable[str] | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Every tensor of the file (or only those under `prefixes`), read in one pass.

    Floating tensors are cast to `dtype` when given; integer and boolean tensors keep their dtype.
    """
    from safetensors import safe_open

    path = Path(path)
    _require_safetensors(path)
    wanted = tuple(prefixes) if prefixes is not None else None
    out: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if wanted is not None and not key.startswith(wanted):
                continue
            tensor = handle.get_tensor(key)
            target = dtype if (dtype is not None and tensor.is_floating_point()) else tensor.dtype
            out[key] = tensor.to(device=device, dtype=target)
    return out


def split_by_prefix(
    state: Mapping[str, torch.Tensor], prefixes: Mapping[str, str], *, strip: bool = True
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
    """Partition `state` into one dict per named prefix (prefix stripped unless `strip=False`).

    Keys under no prefix are returned separately so callers can report or reject them.
    """
    parts: dict[str, dict[str, torch.Tensor]] = {name: {} for name in prefixes}
    rest: dict[str, torch.Tensor] = {}
    for key, tensor in state.items():
        for name, prefix in prefixes.items():
            if key.startswith(prefix):
                parts[name][key[len(prefix) :] if strip else key] = tensor
                break
        else:
            rest[key] = tensor
    return parts, rest


def _require_safetensors(path: Path) -> None:
    if path.suffix.lower() not in (".safetensors", ".sft"):
        raise WeightsFormatError(
            f"{path.name}: only safetensors files are read here (pickled checkpoints are never loaded; "
            "GGUF files go through the GGUF loader)"
        )
