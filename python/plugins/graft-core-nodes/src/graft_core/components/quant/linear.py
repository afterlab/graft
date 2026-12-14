"""`QuantLinear`: a linear layer whose weight is a `QuantWeight` (plain buffers), and the marker tensor its `weight` shows.

The forward dequantises per call into the compute dtype (Q4 adds native kernels behind the same module). For ConvRot
formats it rotates the input (x·blockdiag(H), cheaper than rotating the weight back when the batch is small) and uses
the stored basis. `weight` is a zero-cost stand-in of the logical shape (a broadcast scalar) carrying `quant_type`, so
LoRA planning sees the shape and `loras.apply` takes the side path (it never merges into a QuantWeight); dequantising
it (`loading.gguf.dequantize`) returns the real dense weight.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.quant.formats.int8 import rotate
from graft_core.components.quant.spec import QuantBuffers


class QuantMarker:
    """`quant_type` of a stand-in weight: names the format and dequantises the owner."""

    def __init__(self, owner: QuantBuffers):
        self.owner = owner
        self.name = owner.spec.fmt

    def dense(self, dtype: torch.dtype, device: Any = None) -> torch.Tensor:
        return self.owner.dense(dtype, device)

    def __repr__(self) -> str:
        return f"QuantMarker({self.name})"


def stand_in(weight: QuantBuffers, dtype: torch.dtype) -> torch.Tensor:
    t = torch.zeros((), dtype=dtype, device=weight.device).expand(*weight.shape)
    t.quant_type = QuantMarker(weight)
    return t


class QuantLinear(nn.Module):
    """Holds the format buffers (`qweight`), the bias, the compute dtype; LoRA attaches as forward hooks (side path)."""

    def __init__(self, in_features: int, out_features: int, bias: bool, weight: QuantBuffers, compute_dtype: torch.dtype,
                 *, device: Any = "meta"):
        super().__init__()
        if tuple(weight.shape) != (out_features, in_features):
            raise ValueError(f"QuantLinear: weight shape {weight.shape} vs layer [{out_features}, {in_features}]")
        self.in_features, self.out_features = in_features, out_features
        self.compute_dtype = compute_dtype
        self.qweight = weight
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, device=device, dtype=compute_dtype), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @property
    def weight(self) -> torch.Tensor:
        return stand_in(self.qweight, self.compute_dtype)

    @property
    def spec(self):
        return self.qweight.spec

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w, dt = self.qweight, self.compute_dtype
        if w.convrot and w.rotated_forward:
            x = rotate(x.to(torch.float32), w.convrot).to(dt)
            weight = w.dense_rotated(dt, x.device)
        else:
            x = x.to(dt)
            weight = w.dense(dt, x.device)
        bias = None if self.bias is None else self.bias.to(device=x.device, dtype=dt)
        return F.linear(x, weight, bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, compute={self.compute_dtype}"
