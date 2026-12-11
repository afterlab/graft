"""The byte layout of a tensor bundle, shared by every transport (shared memory, chunks, file).

Tensors are stored contiguously in the order given, each starting at a multiple of 64 bytes, little
endian, described by `TensorView {name, dtype, shape, offset}` with safetensors dtype names. The Rust
host computes the same layout (`leaxer-workers/src/transfer/layout.rs`); both sides validate every view
they receive before touching memory.
"""

from __future__ import annotations

from math import prod
from typing import Any

import leaxer as lx

from leaxer_worker import _protocol as p

ALIGN = 64
MIN_SEGMENT = 1 << 20
CHUNK_SIZE = 16 << 20
# One bundle never exceeds this; larger values are refused instead of exhausting memory.
MAX_BUNDLE_BYTES = 32 << 30

# safetensors dtype name -> (torch attribute, bytes per element)
DTYPES: dict[str, tuple[str, int]] = {
    "F64": ("float64", 8), "F32": ("float32", 4), "F16": ("float16", 2), "BF16": ("bfloat16", 2),
    "I64": ("int64", 8), "I32": ("int32", 4), "I16": ("int16", 2), "I8": ("int8", 1),
    "U64": ("uint64", 8), "U32": ("uint32", 4), "U16": ("uint16", 2), "U8": ("uint8", 1),
    "BOOL": ("bool", 1), "F8_E4M3": ("float8_e4m3fn", 1), "F8_E5M2": ("float8_e5m2", 1),
}


def torch_dtype(torch: Any, name: str) -> Any:
    entry = DTYPES.get(name)
    dtype = getattr(torch, entry[0], None) if entry else None
    if dtype is None:
        raise lx.Unsupported(f"tensor dtype {name} is not supported by this worker")
    return dtype


def dtype_name(torch: Any, dtype: Any) -> str:
    for name, (attr, _) in DTYPES.items():
        if getattr(torch, attr, None) is dtype:
            return name
    raise lx.Unsupported(f"tensor dtype {dtype} cannot be transferred")


def align(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


def size_class(n: int) -> int:
    """Pool size class for a segment: quarter steps between powers of two (waste at most 25 %)."""
    if n <= MIN_SEGMENT:
        return MIN_SEGMENT
    base = 1 << (n.bit_length() - 1)
    step = base >> 2
    return base + -(-(n - base) // step) * step


def nbytes(dtype: str, shape: list[int]) -> int:
    entry = DTYPES.get(dtype)
    if entry is None:
        raise lx.Unsupported(f"tensor dtype {dtype} is not supported by this worker")
    if any(not isinstance(d, int) or d < 0 for d in shape):
        raise lx.UserError(f"invalid tensor shape {shape}")
    return prod(shape) * entry[1]


def plan(torch: Any, tensors: dict[str, Any]) -> tuple[list[p.TensorView], int]:
    """Views (with offsets) for `tensors` in order, and the total bundle length."""
    views: list[p.TensorView] = []
    offset = 0
    for name, t in tensors.items():
        shape = [int(d) for d in t.shape]
        dtype = dtype_name(torch, t.dtype)
        views.append(p.TensorView(name=name, dtype=dtype, shape=shape, offset=offset))
        offset = align(offset + nbytes(dtype, shape))
    total = offset
    if total > MAX_BUNDLE_BYTES:
        raise lx.UserError(f"a value of {total >> 20} MiB is too large to transfer")
    return views, total


def validate(views: list[p.TensorView], length: int) -> None:
    """Every view lies inside the bundle, is aligned, has a known dtype and a sane shape."""
    if length < 0 or length > MAX_BUNDLE_BYTES:
        raise lx.UserError(f"bundle length {length} is out of range")
    seen: set[str] = set()
    for v in views:
        if not v.name or v.name in seen:
            raise lx.UserError(f"bundle tensor name {v.name!r} is empty or repeated")
        seen.add(v.name)
        size = nbytes(v.dtype, v.shape)
        if v.offset < 0 or v.offset % ALIGN or v.offset + size > length:
            raise lx.UserError(f"tensor {v.name} (offset {v.offset}, {size} bytes) does not fit a bundle of {length} bytes")
