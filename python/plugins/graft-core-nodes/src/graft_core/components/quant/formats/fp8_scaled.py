"""fp8 weights with one per-tensor scale: new-style (`float8_e4m3fn` / `float8_e5m2` layers with `weight_scale` and an
optional `input_scale`, the "hq" variant) and legacy (`scaled_fp8` marker, `scale_weight` / `scale_input`, renamed at read).

The writer (`quantize_fp8_scaled`) stores scale = amax / finfo(fp8).max, the dequant scale `torch._scaled_mm` takes
as `scale_b`. The scale is kept at or above the smallest normal fp16 value, so neither it nor the reciprocal used to
quantise (computed in fp32) underflows when a caller computes in fp16.
"""

from __future__ import annotations

from typing import Any

import torch

from graft_core.components.quant.formats.float import nearest_downcast, stochastic_downcast
from graft_core.components.quant.spec import QuantBuffers

FP16_TINY = float(torch.finfo(torch.float16).tiny)  # 2**-14


class Fp8ScaledWeight(QuantBuffers):
    fmt = "fp8_scaled"
    required = ("weight", "weight_scale")
    optional = ("input_scale",)

    def _dense_rotated(self, dtype: torch.dtype, device: Any = None) -> torch.Tensor:
        device = device if device is not None else self.weight.device
        work = dtype if dtype in (torch.bfloat16, torch.float16) else torch.float32  # fp8 is exact in both; scale ≥ fp16 tiny
        scale = self.weight_scale.to(device=device, dtype=torch.float32).reshape(-1)[0].to(work)
        return (self.weight.to(device=device).to(work) * scale).to(dtype)

    def rows(self, index: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        scale = self.weight_scale.to(torch.float32).reshape(-1)[0]
        return (self.weight[index.to(self.weight.device)].to(torch.float32) * scale).to(dtype)

    @staticmethod
    def quantize(w: torch.Tensor, *, dtype: torch.dtype = torch.float8_e4m3fn, stochastic: bool = False,
                 seed: int | None = None, key: str | None = None) -> dict[str, torch.Tensor]:
        q, scale = quantize_fp8_scaled(w, dtype=dtype, stochastic=stochastic, seed=seed, key=key)
        return {"weight": q, "weight_scale": scale}


def fp8_scale(w: torch.Tensor, dtype: torch.dtype = torch.float8_e4m3fn) -> torch.Tensor:
    """The per-tensor dequant scale amax / finfo(dtype).max (fp32 scalar, never below the fp16 normal minimum)."""
    amax = w.detach().abs().amax().to(torch.float32)
    return (amax / torch.finfo(dtype).max).clamp_min(FP16_TINY)


def quantize_fp8_scaled(w: torch.Tensor, *, dtype: torch.dtype = torch.float8_e4m3fn, stochastic: bool = False,
                        seed: int | None = None, key: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """`(fp8 weight, fp32 scalar scale)` with weight ≈ fp8 * scale; seeded stochastic rounding on request."""
    scale = fp8_scale(w, dtype)
    scaled = w.to(torch.float32) * (1.0 / scale)
    q = stochastic_downcast(scaled, dtype, seed=seed, key=key) if stochastic else nearest_downcast(scaled, dtype)
    return q, scale
