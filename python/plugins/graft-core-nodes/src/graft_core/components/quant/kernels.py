"""GGUF weights for language models that write text: a matmul per token cannot afford to decode the layer first, which is what a
`GGUFLinear` does.

- `kernel_weight`: a linear's weight in the form of torch's 4-bit kernel (`formats.int4`).
- `BlockTable`: an embedding table that stays as the file's blocks in host memory; a lookup decodes the rows it needs.

`work` is the device the bytes are worked on, a band of rows at a time, so a large layer needs no more memory there than a
small one; the result lands on `device`.
"""

from __future__ import annotations

from typing import Any

import torch

from graft_core.components.quant import ggml
from graft_core.components.quant.formats.int4 import Int4Weight
from graft_core.components.quant.spec import QuantBuffers, QuantSpec


def _raw(tensor: Any) -> torch.Tensor:
    return (tensor.as_tensor() if hasattr(tensor, "as_tensor") else tensor).view(torch.uint8)


def _sizes(tensor: Any) -> tuple[str, int, int]:
    import gguf

    block, size = gguf.GGML_QUANT_SIZES[tensor.quant_type]
    return tensor.quant_type.name, block, size


def kernel_weight(tensor: Any, *, device: Any, work: Any) -> QuantBuffers:
    """The kernel form of a 2-D GGUF block tensor (`quant_type`; `columns`, when set, is the order its groups of 32 columns go in)."""
    return Int4Weight.from_ggml(_raw(tensor), *_sizes(tensor), device=device, work=work, columns=getattr(tensor, "columns", None))


class BlockTable(QuantBuffers):
    """An embedding table as GGML blocks."""

    def __init__(self, tensor: Any):
        self.kind, self.block, self.size = _sizes(tensor)
        raw = _raw(tensor)
        super().__init__(QuantSpec(f"gguf:{self.kind.lower()}", source="gguf"), (raw.shape[0], raw.shape[1] // self.size * self.block), {"weight": raw})

    def _decode(self, raw: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return ggml.dequantize_tensor(raw, self.kind, self.block, self.size, (raw.shape[0], self.shape[1]), dtype)

    def rows(self, index: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return self._decode(self.weight[index.to(self.weight.device)], dtype)

    def _dense_rotated(self, dtype: torch.dtype, device: Any = None) -> torch.Tensor:
        return self._decode(self.weight if device is None else self.weight.to(device), dtype)
