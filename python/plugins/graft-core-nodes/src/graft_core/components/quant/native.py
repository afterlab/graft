"""Native low-precision matmuls behind `QuantLinear`: scaled fp8 and int8, plain torch around the two torch ops.

Both return None when the shapes do not fit the kernel (the caller dequantises). int8 activation quantisation is plain
torch (per-token scale) so a compile pass can fuse it with the neighbouring ops.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448
_TINY = float(torch.finfo(torch.float16).tiny)  # the dynamic activation scale's floor (an all-zero input)


def _pad_rows(x: torch.Tensor, multiple: int, at_least: int = 0) -> torch.Tensor:
    m = x.shape[0]
    target = max(-(-m // multiple) * multiple, at_least)
    return F.pad(x, (0, 0, 0, target - m)) if target != m else x


def fp8_linear(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, input_scale: torch.Tensor | None,
               bias: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor | None:
    """x [..., K] @ weight [N, K] (float8_e4m3fn, per-tensor scale). Activations are scaled by the file's input scale, or
    without one by this call's own (amax / 448, so no activation is clipped: a unit scale clipped every value past 448 and
    left the small ones in fp8's subnormal range), then clamped to +-448 and cast; more than 2-D inputs are flattened; bias
    in `dtype`."""
    n, k = weight.shape
    if weight.dtype != torch.float8_e4m3fn or k % 16 or n % 16 or dtype not in (torch.bfloat16, torch.float16):
        return None
    lead = x.shape[:-1]
    x2 = x.reshape(-1, k).to(dtype)
    m = x2.shape[0]
    x2 = _pad_rows(x2, 16)
    if input_scale is not None:
        s_a = input_scale.to(device=x.device, dtype=torch.float32).reshape(())
        x2 = x2 * (1.0 / s_a).to(dtype)
    else:
        s_a = (x2.abs().amax().to(torch.float32) / _FP8_MAX).clamp_min(_TINY)
        x2 = (x2.to(torch.float32) * (1.0 / s_a)).to(dtype)
    xq = x2.clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    s_b = weight_scale.to(device=x.device, dtype=torch.float32).reshape(-1)[0]
    y = torch._scaled_mm(xq, weight.to(x.device).t(), s_a, s_b, out_dtype=dtype)
    if isinstance(y, tuple):  # older torch returned (out, amax)
        y = y[0]
    y = y[:m]
    if bias is not None:
        y = y + bias.to(device=x.device, dtype=dtype)
    return y.reshape(*lead, n)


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
    acc = torch._int_mm(xq, weight.to(x.device).t())[:m]
    s_w = weight_scale.to(device=x.device, dtype=torch.float32).reshape(1, -1)
    y = acc.to(torch.float32) * s_x * s_w
    if correction is not None:
        groups = correction.shape[0]
        y = y + xf.reshape(m, groups, k // groups).sum(-1) @ correction.to(device=x.device, dtype=torch.float32)
    y = y.to(dtype)
    if bias is not None:
        y = y + bias.to(device=x.device, dtype=dtype)
    return y.reshape(*lead, n)
