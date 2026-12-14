"""Quantised-weight types shared by every format: `QuantSpec`, the `QuantWeight` protocol and its buffer base class.

A `QuantWeight` is plain module state (registered buffers), never a tensor subclass, so offload hooks, `.to()` and
torch.compile see ordinary tensors. Its buffers keep the file's component names (`weight`, `weight_scale`, ...), its
`shape` is the logical (unpadded) `[out, in]` shape, and `dense()` returns the weight in the original basis
(rotations undone, padding removed, AWQ scale folded in).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol, runtime_checkable

import torch
from torch import nn

from graft_core.loading.meta import LoadError

FORMATS = ("bf16", "fp16", "fp32", "fp8_e4m3fn", "fp8_e5m2", "fp8_scaled", "fp8_scaled_hq", "int8_rowwise", "int8_convrot", "w3a8",
           "w4a8", "w5a8", "w6a8", "convrot_w4a4", "nvfp4", "mxfp8", "gguf:<ggml type>", "nf4", "svdq_int4")


class UnsupportedFormat(LoadError, ValueError):
    """The file's quantisation format, or one of its tensors, is not understood; the message names the tensors."""


@dataclass(frozen=True)
class QuantSpec:
    fmt: str
    group_size: int | None = None
    convrot: int | None = None  # rotation group (256, 1024)
    bits: int | None = None
    codebook: bool = False
    full_precision_mm: bool = False
    input_scale: bool = False
    awq: bool = False
    source: str = ""  # "comfy_quant" | "_quantization_metadata" | "scaled_fp8" | "quantization_config" | "shape" | "gguf" | "dtype"


@runtime_checkable
class QuantWeight(Protocol):
    """Plain-buffer module state, never a tensor subclass (offload hooks and torch.compile must work)."""

    spec: QuantSpec
    shape: tuple[int, ...]

    def dense(self, dtype: torch.dtype, device: Any = None) -> torch.Tensor: ...

    def nbytes(self) -> int: ...


class QuantBuffers(nn.Module):
    """Base of every built-in format: the file's component tensors as buffers, the logical shape and the spec.

    Subclasses set `fmt`, `required` and `optional` (component suffixes after the layer prefix) and implement
    `_dense_rotated` (the stored basis) or `dense`. `convrot` (the rotation group, or None) says whether the stored
    weight is `W·blockdiag(H)ᵀ`; `dense` undoes it, `QuantLinear` instead rotates the input when that is cheaper.
    """

    fmt: ClassVar[str] = ""
    rotated_forward: ClassVar[bool] = True  # QuantLinear may rotate the input instead of the weight
    required: ClassVar[tuple[str, ...]] = ("weight",)
    optional: ClassVar[tuple[str, ...]] = ()

    def __init__(self, spec: QuantSpec, shape: tuple[int, int], tensors: Mapping[str, torch.Tensor]):
        super().__init__()
        self.spec = spec
        self.shape = (int(shape[0]), int(shape[1]))
        missing = [s for s in self.required if s not in tensors]
        if missing:
            raise UnsupportedFormat(f"{spec.fmt}: missing component tensors {missing}")
        unknown = sorted(set(tensors) - set(self.required) - set(self.optional))
        if unknown:
            raise UnsupportedFormat(f"{spec.fmt}: unknown component tensors {unknown}")
        for name, t in tensors.items():
            self.register_buffer(name, t)

    @classmethod
    def logical_shape(cls, tensors: Mapping[str, torch.Tensor], spec: QuantSpec) -> tuple[int, int]:
        """The `[out, in]` shape the stored tensors describe (padded formats: the padded shape; `fit` trims it)."""
        w = tensors["weight"]
        return int(w.shape[0]), int(w.shape[1])

    def fit(self, shape: tuple[int, int]) -> None:
        """Adopt the layer's logical shape: equal to the stored one, or smaller by the format's padding only."""
        n, k = int(shape[0]), int(shape[1])
        sn, sk = self.shape
        if (n, k) != (sn, sk) and not (n <= sn < n + 128 and k <= sk < k + 128 and self.spec.fmt in ("nvfp4", "mxfp8")):
            raise UnsupportedFormat(f"{self.spec.fmt} weight stored as {self.shape} does not fit a [{n}, {k}] layer")
        self.shape = (n, k)

    def configure(self, options: Mapping[str, Any]) -> None:
        """Per-layer options from the file's config (nibble order, group sizes); most formats need none."""

    @property
    def convrot(self) -> int | None:
        return self.spec.convrot

    @property
    def device(self) -> torch.device:
        return self.weight.device

    def nbytes(self) -> int:
        return sum(b.numel() * b.element_size() for b in self.buffers())

    def _dense_rotated(self, dtype: torch.dtype, device: Any = None) -> torch.Tensor:
        raise NotImplementedError

    def dense_rotated(self, dtype: torch.dtype, device: Any = None) -> torch.Tensor:
        """The weight in its stored (rotated) basis, `[out, in]`."""
        return self._dense_rotated(dtype, device)

    def dense(self, dtype: torch.dtype, device: Any = None) -> torch.Tensor:
        w = self._dense_rotated(torch.float32, device)
        if self.convrot:
            from graft_core.components.quant.formats.int8 import rotate

            w = rotate(w, self.convrot)
        return w.to(dtype)

    def rows(self, index: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Rows `index` of the dense weight (embeddings). Formats with a cheap row gather override this."""
        return self.dense(dtype)[index.to(self.device)]

    def extra_repr(self) -> str:
        return f"{self.spec.fmt}, shape={self.shape}"


def is_quant_weight(value: Any) -> bool:
    return isinstance(value, QuantBuffers) or (isinstance(value, nn.Module) and isinstance(value, QuantWeight))
