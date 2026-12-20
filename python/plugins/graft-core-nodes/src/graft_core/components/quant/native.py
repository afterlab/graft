"""Native low-precision matmuls behind `QuantLinear`: scaled fp8, int8 and packed 4 bits, plain torch around the torch ops.

All return None when the shapes do not fit the kernel (the caller dequantises). int8 activation quantisation is plain
torch (per-token scale) so a compile pass can fuse it with the neighbouring ops.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from graft_core.components.quant.formats.int4 import Int4Weight

_FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448
_TINY = float(torch.finfo(torch.float16).tiny)  # the dynamic activation scale's floor (an all-zero input)


def _pad_rows(x: torch.Tensor, multiple: int, at_least: int = 0) -> torch.Tensor:
    m = x.shape[0]
    target = max(-(-m // multiple) * multiple, at_least)
    return F.pad(x, (0, 0, 0, target - m)) if target != m else x


def _fp8_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x [M, K] float32 as e4m3 with one scale per row (amax / 448, so nothing clips)."""
    s = (x.abs().amax(dim=-1, keepdim=True) / _FP8_MAX).clamp_min(_TINY)
    return (x / s).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn), s


def _mm(a: torch.Tensor, b: torch.Tensor, s_a: torch.Tensor, s_b: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    y = torch._scaled_mm(a, b, s_a, s_b, out_dtype=dtype)
    return y[0] if isinstance(y, tuple) else y  # older torch returned (out, amax)


def fp8_linear(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, input_scale: torch.Tensor | None,
               bias: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor | None:
    """x [..., K] @ weight [N, K] (float8_e4m3fn, per-tensor scale). Activations are scaled by the file's input scale, or
    without one quantised per token as two e4m3 terms, the value and its rounding residual (amax / 448 each, so nothing
    clips). One term rounds every activation to 3 mantissa bits, about 2.5 % error per layer, which left one denoise step of
    a Krea 2 fp8 model at 31-32 dB from the dequantised bf16 result; with the residual a layer's error (about 0.2 %) is below
    the bf16 dequant path's. That costs a second matmul, so `policy` runs fp8 natively only when asked. More than 2-D
    inputs are flattened; bias in `dtype`."""
    n, k = weight.shape
    if weight.dtype != torch.float8_e4m3fn or k % 16 or n % 16 or dtype not in (torch.bfloat16, torch.float16):
        return None
    lead = x.shape[:-1]
    x2 = x.reshape(-1, k).to(dtype)
    m = x2.shape[0]
    x2 = _pad_rows(x2, 16)
    s_b = weight_scale.to(device=x.device, dtype=torch.float32).reshape(-1)[0]
    w_t = weight.to(x.device).t()
    if input_scale is not None:
        s_a = input_scale.to(device=x.device, dtype=torch.float32).reshape(())
        x2 = x2 * (1.0 / s_a).to(dtype)
        xq = x2.clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
        y = _mm(xq, w_t, s_a, s_b, dtype)[:m]
    else:
        xf = x2.to(torch.float32)
        q1, s1 = _fp8_rows(xf)
        q2, s2 = _fp8_rows(xf - q1.to(torch.float32) * s1)  # the rounding residual of the first term
        one = torch.ones((), device=x.device, dtype=torch.float32)
        y = (_mm(q1, w_t, one, s_b, torch.float32) * s1 + _mm(q2, w_t, one, s_b, torch.float32) * s2)[:m].to(dtype)
    if bias is not None:
        y = y + bias.to(device=x.device, dtype=dtype)
    return y.reshape(*lead, n)


def int4_linear(x: torch.Tensor, w: Int4Weight, bias: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor | None:
    """x [..., K] @ a weight of 4-bit codes."""
    if dtype != torch.bfloat16:
        return None
    n, k = w.shape
    y = w.matmul(x.reshape(-1, k).to(dtype))
    if bias is not None:
        y = y + bias.to(device=x.device, dtype=dtype)
    return y.reshape(*x.shape[:-1], n)


def int8_linear(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, bias: torch.Tensor | None,
                dtype: torch.dtype, correction: torch.Tensor | None = None) -> torch.Tensor | None:
    """x [..., K] (already in the stored basis) @ weight [N, K] int8 with a per-row scale. The activation is quantised
    per token (symmetric, +-127); `torch._int_mm` needs M > 16, K and N multiples of 8, so M is padded.
    `correction` [K/g, N] adds the asymmetric per-group offset of decoded w*a8 weights."""
    n, k = weight.shape
    if weight.dtype != torch.int8 or k % 8 or n % 8:
        return None
    lead = x.shape[:-1]
    xf = x.reshape(-1, k).to(torch.float32)
    m = xf.shape[0]
    s_x = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(torch.finfo(torch.float32).tiny)
    xq = torch.round(xf / s_x).clamp_(-127, 127).to(torch.int8)
    xq = _pad_rows(xq, 8, at_least=32)
    y = torch._int_mm(xq, weight.to(x.device).t())[:m].to(torch.float32)
    s_w = weight_scale.to(device=x.device, dtype=torch.float32).reshape(1, -1)
    y = y.mul_(s_x).mul_(s_w)  # in place: for a wide layer each copy is the largest tensor of the call
    if correction is not None:
        groups = correction.shape[0]
        y = y + xf.reshape(m, groups, k // groups).sum(-1) @ correction.to(device=x.device, dtype=torch.float32)
    y = y.to(dtype)
    if bias is not None:
        y = y + bias.to(device=x.device, dtype=dtype)
    return y.reshape(*lead, n)
