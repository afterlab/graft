"""Read a weights file once and split it by key prefix; write safetensors files tensor by tensor.

`read_header` parses only the header (safetensors JSON or the GGUF tensor table; no tensor data), which
is what model detection and key-map tracing need. A Hugging Face folder of safetensors shards (`model-00001-of-00002.safetensors`,
...) reads as one file: `read_header` and `open_state_dict` merge its top-level shards (`shards`). `open_state_dict` reads the tensors in one pass
(a memory-mapped `safe_open` handle, or the GGUF reader in `loading.gguf`), optionally casting floating
tensors and moving them to a device tensor by tensor so the CPU never holds two copies of a large
checkpoint. GGUF block-quantised tensors stay quantised. `write_safetensors` streams tensors to disk
one at a time, so converting a 24 GB checkpoint never holds the whole output in memory.
"""

from __future__ import annotations

import json
import os
import struct
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import graft as g
import torch

# A safetensors header larger than this is treated as corrupt rather than read into memory.
_MAX_HEADER_BYTES = 256 * 1024 * 1024

V = TypeVar("V")


class WeightsFormatError(g.ModelLoadError, ValueError):
    """The file is not a readable weights file of a supported format."""


@dataclass(frozen=True)
class TensorInfo:
    """A tensor as a file's header describes it; `dtype` is the safetensors name (`F16`, `BF16`) or the GGUF type."""

    dtype: str
    shape: tuple[int, ...]


def shards(path: str | Path) -> list[Path]:
    """The safetensors shards of a model folder (top level, sorted), or the file itself. A folder without any is refused."""
    path = Path(path)
    if not path.is_dir():
        return [path]
    found = sorted(p for p in path.glob("*.safetensors") if p.is_file())
    if not found:
        raise WeightsFormatError(f"{path.name}: a folder without safetensors weights")
    return found


def read_header(path: str | Path) -> tuple[dict[str, TensorInfo], dict[str, object]]:
    """Tensor names with dtype/shape, and the free-form metadata, of a safetensors or GGUF file, or of a folder of safetensors
    shards (the metadata of its first shard; a name in two shards is refused).

    GGUF dtypes are GGML type names (`Q8_0`, `Q4_K`, `F16`, ...); shapes are in torch order.
    """
    path = Path(path)
    if path.is_dir():
        tensors: dict[str, TensorInfo] = {}
        meta: dict[str, object] | None = None
        for shard in shards(path):
            part, part_meta = read_header(shard)
            if twice := sorted(set(part) & set(tensors))[:1]:
                raise WeightsFormatError(f"{path.name}: {twice[0]} is in two shards")
            tensors.update(part)
            meta = part_meta if meta is None else meta
        return tensors, meta or {}
    if is_gguf(path):
        from graft_core.loading.gguf import read_gguf_header

        table, meta = read_gguf_header(path)
        return {k: TensorInfo(kind, shape) for k, (kind, shape) in table.items()}, meta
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

    Floating tensors are cast to `dtype` when given; integer and boolean tensors keep their dtype, and
    GGUF block-quantised tensors stay quantised (`GGUFParameter`).
    """
    from safetensors import safe_open

    path = Path(path)
    if path.is_dir():
        merged: dict[str, torch.Tensor] = {}
        for shard in shards(path):
            merged.update(open_state_dict(shard, prefixes=prefixes, device=device, dtype=dtype))
        return merged
    if is_gguf(path):
        from graft_core.loading.gguf import open_gguf

        return open_gguf(path, prefixes=prefixes, device=device, dtype=dtype)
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


def dequantize_scaled_fp8(state: Mapping[str, torch.Tensor], dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """`state` with every scaled-fp8 weight (`P.weight` in float8 and a one-value `P.weight_scale`, as the Merge nodes write them
    with the fp8 store) turned into `dtype` and its scale key dropped. Other tensors are passed through; the input is not changed."""
    fp8 = (torch.float8_e4m3fn, torch.float8_e5m2)
    out = dict(state)
    for key in [k for k in state if k.endswith(".weight_scale")]:
        weight = key[: -len("_scale")]
        if weight in out and out[weight].dtype in fp8:
            out[weight] = (out[weight].to(torch.float32) * out.pop(key).to(torch.float32).reshape(-1)[0]).to(dtype)
    return out


def split_by_prefix(
    state: Mapping[str, V], prefixes: Mapping[str, str], *, strip: bool = True
) -> tuple[dict[str, dict[str, V]], dict[str, V]]:
    """Partition `state` into one dict per named prefix (prefix stripped unless `strip=False`).

    Keys under no prefix are returned separately so callers can report or reject them. Values are
    passed through untouched (tensors, or header entries for header-only callers).
    """
    parts: dict[str, dict[str, V]] = {name: {} for name in prefixes}
    rest: dict[str, V] = {}
    for key, tensor in state.items():
        for name, prefix in prefixes.items():
            if key.startswith(prefix):
                parts[name][key[len(prefix) :] if strip else key] = tensor
                break
        else:
            rest[key] = tensor
    return parts, rest


def strip_prefixes(state: Mapping[str, V], prefixes: Sequence[str]) -> dict[str, V]:
    """Every key with the first matching prefix removed; keys under none of them are kept as they are."""
    parts, rest = split_by_prefix(state, {prefix: prefix for prefix in prefixes})
    for part in parts.values():
        rest.update(part)
    return rest


VAE_PREFIXES = ("first_stage_model.", "vae.", "ae.")  # what checkpoints and VAE files put before the names of a VAE's tensors


def select_prefix(state: Mapping[str, V], prefixes: Sequence[str]) -> dict[str, V]:
    """The keys under the first of `prefixes` that occurs in `state`, prefix removed (other keys dropped).

    A file exported without any of the prefixes is returned whole.
    """
    for prefix in prefixes:
        if any(key.startswith(prefix) for key in state):
            return split_by_prefix(state, {prefix: prefix})[0][prefix]
    return dict(state)


# torch dtype -> safetensors dtype tag.
SAFETENSORS_DTYPES = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.float8_e5m2: "F8_E5M2",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}


def write_safetensors(
    path: str | Path,
    specs: Mapping[str, tuple[torch.dtype, tuple[int, ...]]],
    produce: Callable[[str], torch.Tensor],
    *,
    metadata: Mapping[str, str] | None = None,
) -> int:
    """Write a safetensors file whose tensors are produced one at a time, in `specs` order.

    `specs` gives each tensor's dtype and shape up front (the header precedes the data); `produce(name)`
    must return exactly that. The file is written to a temporary name and renamed when complete.
    Returns the number of bytes written.
    """
    path = Path(path)
    header: dict[str, object] = {"__metadata__": dict(metadata)} if metadata else {}
    offset = 0
    for name, (dtype, shape) in specs.items():
        size = torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
        header[name] = {"dtype": SAFETENSORS_DTYPES[dtype], "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob += b" " * (-len(blob) % 8)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        for name, (dtype, shape) in specs.items():
            tensor = produce(name)
            if tensor.dtype != dtype or tuple(tensor.shape) != tuple(shape):
                raise ValueError(f"{name}: produced {tensor.dtype} {tuple(tensor.shape)}, header says {dtype} {shape}")
            data = tensor.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy()
            f.write(data.tobytes())
    _replace(tmp, path)
    return 8 + len(blob) + offset


def _replace(src: Path, dst: Path) -> None:
    """`os.replace`, retried on Windows for about 2.5 s: there a file another worker has open or a scanner
    is reading cannot be replaced for that moment (PermissionError, WinError 5 or 32)."""
    pause = 0.02
    for _ in range(9 if sys.platform == "win32" else 0):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            time.sleep(pause)
            pause = min(pause * 2, 0.5)
    os.replace(src, dst)


def is_gguf(path: str | Path) -> bool:
    """Whether the file is a GGUF file, by its name."""
    return Path(path).suffix.lower() == ".gguf"


def _require_safetensors(path: Path) -> None:
    if path.suffix.lower() not in (".safetensors", ".sft"):
        raise WeightsFormatError(
            f"{path.name}: only safetensors and GGUF files are read (pickled checkpoints are never loaded)"
        )
