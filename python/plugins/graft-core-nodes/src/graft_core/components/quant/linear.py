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
from graft import is_out_of_memory
from torch import nn

from graft_core.components.quant import native, policy
from graft_core.components.quant.formats.int4 import Int4Weight
from graft_core.components.quant.formats.int8 import hadamard, rotate
from graft_core.components.quant.spec import QuantBuffers


PART = 64 << 20  # numbers of the widest side an int8 matmul works on at once (256 MB each in float32)
MIN_ROWS = 256  # tokens a matmul short of memory still takes at once


@torch.compiler.disable
def dequant_weight(w: QuantBuffers, dtype: torch.dtype, device: Any, rotated: bool) -> torch.Tensor:
    """The weight cast/dequant helper (kept out of torch.compile: it is a pure data transform)."""
    return w.dense_rotated(dtype, device) if rotated else w.dense(dtype, device)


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
                 *, device: Any = "meta", compute: str | None = None):
        super().__init__()
        if tuple(weight.shape) != (out_features, in_features):
            raise ValueError(f"QuantLinear: weight shape {weight.shape} vs layer [{out_features}, {in_features}]")
        self.in_features, self.out_features = in_features, out_features
        self.compute_dtype = compute_dtype
        self.qweight = weight
        self.compute = policy.configured_mode(compute)
        self._routes: dict[Any, str] = {}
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

    def route(self, device: Any) -> str:
        """`native` or `dequant` on `device` (cached per device); `decode` layers run native: int8 since the load, or
        packed and decoded to int8 by each call."""
        device = torch.device(device)
        route = self._routes.get(device)
        if route is None:
            route = policy.decide(self.qweight.spec, policy.capabilities(device), self.compute, compute_dtype=self.compute_dtype)
            if route == policy.DECODE:
                route = policy.NATIVE
            self._routes[device] = route
        return route

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w, dt = self.qweight, self.compute_dtype
        rotate_input = bool(w.convrot and w.rotated_forward)
        if self.route(x.device) == policy.NATIVE:
            try:
                y = self._run_native(x, w, dt, rotate_input)
            except RuntimeError as e:
                if is_out_of_memory(e):  # says nothing about the kernel: the memory manager makes room and runs the call again
                    raise
                policy.fallback(w.spec.fmt, e)  # a shape or driver the kernel refuses: dequantise this call
                y = None
            if y is not None:
                policy.note(w.spec.fmt, "native")
                return y
        policy.note(w.spec.fmt, "dequant")
        if rotate_input:
            x = rotate(x.to(torch.float32), w.convrot)
        x = x.to(dt)
        weight = dequant_weight(w, dt, x.device, rotate_input)
        bias = None if self.bias is None else self.bias.to(device=x.device, dtype=dt)
        return F.linear(x, weight, bias)

    def _run_native(self, x: torch.Tensor, w: QuantBuffers, dt: torch.dtype, rotate_input: bool) -> torch.Tensor | None:
        """The native matmul, whole or a part of the tokens at a time; when the card is short of memory, in smaller parts."""
        if torch.compiler.is_compiling() or not self._splits():
            return self._native(rotate(x.to(torch.float32), w.convrot) if rotate_input else x, w, dt)
        tokens = x.numel() // self.in_features
        rows = min(self._rows(), tokens)
        while True:
            try:
                if rows >= tokens:
                    return self._native(rotate(x.to(torch.float32), w.convrot) if rotate_input else x, w, dt)
                return self._native_in_parts(x, w, dt, rotate_input, rows)
            except RuntimeError as e:
                if rows <= MIN_ROWS or not is_out_of_memory(e):
                    raise
            rows = max(MIN_ROWS, rows // 2 // 8 * 8)  # outside the except block: the failed attempt's tensors are gone

    def _splits(self) -> bool:
        """Whether the matmul can take its tokens in parts: int8 weights as they are (packed ones would decode once per part)."""
        weight = getattr(self.qweight, "weight", None)
        return weight is not None and weight.dtype == torch.int8 and not hasattr(self.qweight, "decode_int8")

    def _rows(self) -> int:
        """Tokens per int8 matmul. It holds its result twice over in 4-byte numbers: 3.4 GB for 81 frames at 832x480 of a 14B
        model in one go."""
        return max(32, PART // max(self.in_features, self.out_features) // 8 * 8)

    def matmul_bytes(self) -> int:
        """Device bytes a native int8 call holds at most beside its input and output (0 for a layer on another route)."""
        if not self._splits() or not torch.cuda.is_available() or self.route("cuda") != policy.NATIVE:
            return 0
        return self._rows() * (8 * self.out_features + 13 * self.in_features)  # the result as int32 and float32; the input as float32 (3) and int8

    def _native_in_parts(self, x: torch.Tensor, w: QuantBuffers, dt: torch.dtype, rotate_input: bool, rows: int) -> torch.Tensor | None:
        """The native int8 matmul `rows` tokens at a time: the same numbers (activations are quantised per token)."""
        flat = x.reshape(-1, self.in_features)
        out = torch.empty(flat.shape[0], self.out_features, device=x.device, dtype=dt)
        for i in range(0, flat.shape[0], rows):
            part = flat[i : i + rows]
            y = self._native(rotate(part.to(torch.float32), w.convrot) if rotate_input else part, w, dt)
            if y is None:
                return None
            out[i : i + rows] = y
        return out.reshape(*x.shape[:-1], self.out_features)

    def _native(self, x: torch.Tensor, w: QuantBuffers, dt: torch.dtype) -> torch.Tensor | None:
        if hasattr(w, "decode_int8"):  # packed w*a8: the int8 grid for this call only
            w = w.decode_int8(x.device)
        if isinstance(w, Int4Weight):
            return native.int4_linear(x, w, self.bias, dt)
        if not hasattr(w, "weight_scale"):
            return None
        scale, bias = w.weight_scale, self.bias
        if w.weight.dtype == torch.int8:
            return native.int8_linear(x, w.weight, scale, bias, dt, getattr(w, "weight_correction", None))
        return native.fp8_linear(x, w.weight, scale, getattr(w, "input_scale", None), bias, dt)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, compute={self.compute_dtype}"


def matmul_bytes(module: nn.Module) -> int:
    """The most device memory one native int8 matmul of `module` holds beside the layer's input and output: what a call needs on top
    of an activation estimate made for plain weights."""
    return max((m.matmul_bytes() for m in module.modules() if isinstance(m, QuantLinear)), default=0)


def settle(module: nn.Module, device: Any) -> int:
    """Fill the caches every quantised linear in `module` reads in its forward, for `device`: its route (with it the device's
    capabilities) and the input rotation of convrot formats; returns how many layers. Regional compile calls this before the
    first traced call: a cache filled inside a trace leaves a guard on its empty state, so a later call recompiles into a
    different graph, and the first run of a worker gave another picture for the same seed than the runs after it."""
    device = torch.device(device)
    n = 0
    for m in module.modules():
        if isinstance(m, QuantLinear):
            m.route(device)
            if m.qweight.convrot and m.qweight.rotated_forward:
                hadamard(m.qweight.convrot, device, torch.float32)  # the forward rotates a float32 input
            n += 1
    return n
