"""GGUF weight files: the tensor table without data, and the tensors as torch values.

Tensors are views of the copy-on-write file mapping (file pages, not anonymous memory, so a GGUF model in the `cpu`
tier costs page cache only). Quantised tensors come back as diffusers' `GGUFParameter` (raw blocks as `uint8` rows plus the quant
type), the representation its GGUF linear layer dequantises on the fly, so quantised weights stay
quantised in memory. F32 / F16 / BF16 tensors come back as plain tensors in torch dimension order (GGUF
stores dimensions innermost-first; the reader already returns numpy arrays in torch order).

diffusers' optional hub-fetched GGUF CUDA kernels stay off (`graft_core.loading` sets
`DIFFUSERS_GGUF_CUDA_KERNELS=false` unless the caller chose otherwise); dequantisation runs in torch.

Every type gguf-py can decode is supported (legacy, K-quants, IQ1/2/3/4, TQ1/2, MXFP4, NVFP4): the decoders are
`graft_core.components.quant.ggml`, which also replaces diffusers' own table so its GGUF linear handles them. A file
needs no `general.*` metadata (the tensor table is what is read), and tensors of any rank are kept (Wan's 5-D F32
`patch_embedding`).
"""

from __future__ import annotations

import struct
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch

PLAIN_TYPES = ("F32", "F16", "BF16")


def _reader(path: str | Path):
    """The file mapped copy-on-write: tensors are views of the page cache (no anonymous copy of the weights), and an
    in-place write lands in private pages, never in the file. Metadata arrays are stepped over: gguf-py takes a tokenizer's
    tables apart string by string, which is 4 seconds for every time a language model's file is opened."""
    from gguf import GGUFReader, GGUFValueType

    class Reader(GGUFReader):
        def _get_field_parts(self, orig_offs, raw_type):
            if raw_type != GGUFValueType.ARRAY or self.byte_order == "S":
                return super()._get_field_parts(orig_offs, raw_type)
            data, start = memoryview(self.data), int(orig_offs)
            kind, count = struct.unpack_from("<IQ", data, start)
            item = self.gguf_scalar_to_np.get(kind)
            if count < 2 or (item is None and kind != GGUFValueType.STRING):
                return super()._get_field_parts(orig_offs, raw_type)
            end = start + 12
            if item is not None:
                end += count * np.dtype(item).itemsize
            else:
                for _ in range(count):
                    end += 8 + struct.unpack_from("<Q", data, end)[0]
            return end - start, [], [], [GGUFValueType.ARRAY]

    return Reader(str(path), "c")


def torch_shape(tensor) -> tuple[int, ...]:
    """Logical shape in torch order (GGUF lists dimensions innermost-first)."""
    return tuple(int(d) for d in reversed(tensor.shape))


def read_gguf_header(path: str | Path) -> tuple[dict[str, tuple[str, tuple[int, ...]]], dict[str, object]]:
    """Tensor name -> (GGML type name, torch-order shape), and the scalar metadata fields.

    Array fields (the embedded tokenizer tables) are left out of the metadata; of the tokenizer's, only the chat template is kept.
    """
    reader = _reader(path)
    tensors = {t.name: (t.tensor_type.name, torch_shape(t)) for t in reader.tensors}
    meta: dict[str, object] = {}
    for name, field in reader.fields.items():
        if (name.startswith("tokenizer.") and name != "tokenizer.chat_template") or len(field.data) != 1:
            continue
        try:
            meta[name] = field.contents()
        except Exception:  # noqa: BLE001 - unreadable field types are simply not reported
            continue
    return tensors, meta


def read_gguf_arrays(path: str | Path, names: Iterable[str]) -> dict[str, list]:
    """The array fields `names` of the metadata, such as a tokenizer's tables, as lists of strings or numbers; those the file has, in the order asked for."""
    from gguf import GGUFReader, GGUFValueType

    reader, out = _reader(path), {}
    data = memoryview(reader.data)
    for name in names:
        field = reader.fields.get(name)
        if field is None or not field.types or field.types[0] != GGUFValueType.ARRAY:
            continue
        at = field.offset + 8 + len(name.encode()) + 4  # the length of the name, the name, the type
        kind, count = struct.unpack_from("<IQ", data, at)
        at += 12
        if kind != GGUFValueType.STRING:
            out[name] = np.frombuffer(data, dtype=GGUFReader.gguf_scalar_to_np[GGUFValueType(kind)], count=count, offset=at).tolist()
            continue
        items = out[name] = []
        for _ in range(count):
            size = struct.unpack_from("<Q", data, at)[0]
            items.append(bytes(data[at + 8:at + 8 + size]).decode("utf-8"))
            at += 8 + size
    return out


def open_gguf(
    path: str | Path,
    *,
    prefixes: Iterable[str] | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Every tensor of a GGUF file (or those under `prefixes`).

    Plain floating tensors are cast to `dtype` when given; quantised tensors are never dequantised here.
    """
    from diffusers.quantizers.gguf.utils import GGUFParameter

    from graft_core.components.quant.ggml import DEQUANTIZERS, register_with_diffusers

    register_with_diffusers()
    wanted = tuple(prefixes) if prefixes is not None else None
    out: dict[str, torch.Tensor] = {}
    for tensor in _reader(path).tensors:
        if wanted is not None and not tensor.name.startswith(wanted):
            continue
        kind = tensor.tensor_type
        raw = torch.from_numpy(tensor.data)  # a view of the mapping: file pages until written
        if kind.name in PLAIN_TYPES:
            if kind.name == "BF16":
                raw = raw.view(torch.bfloat16).reshape(torch_shape(tensor))
            value = raw.to(device=device, dtype=dtype if dtype is not None else raw.dtype)
        else:
            if kind.name not in DEQUANTIZERS:
                raise ValueError(f"{tensor.name}: GGML type {kind.name} has no dequantiser")
            value = GGUFParameter(raw, quant_type=kind).to(device)
        out[tensor.name] = value
    return out


def is_quantized(tensor: torch.Tensor) -> bool:
    return getattr(tensor, "quant_type", None) is not None


def quant_name(tensor: torch.Tensor) -> str:
    """GGML type name for a quantised tensor, else the torch dtype name (`float8_e4m3fn`, ...)."""
    kind = getattr(tensor, "quant_type", None)
    return kind.name if kind is not None else str(tensor.dtype).removeprefix("torch.")


def dequantize(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """A plain tensor of `dtype` (dequantising GGUF blocks, or a QuantLinear's stand-in weight, when needed). GGUF blocks are
    decoded straight into `dtype` a chunk at a time (`ggml.dequantize_tensor`): no float32 copy of the weight."""
    marker = getattr(tensor, "quant_type", None)
    if marker is not None and hasattr(marker, "dense"):  # components.quant.QuantMarker
        return marker.dense(dtype, tensor.device)
    if is_quantized(tensor):
        import gguf

        from graft_core.components.quant.ggml import dequantize_tensor

        kind = tensor.quant_type
        block, size = gguf.GGML_QUANT_SIZES[kind]
        raw = tensor.as_tensor() if hasattr(tensor, "as_tensor") else tensor
        raw = raw.view(torch.uint8)
        shape = (*raw.shape[:-1], raw.shape[-1] // size * block)
        return dequantize_tensor(raw, kind.name, block, size, shape, dtype)
    return tensor.to(dtype)
