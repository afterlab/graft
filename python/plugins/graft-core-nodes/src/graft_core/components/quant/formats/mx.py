"""Block-scaled micro formats: nvfp4 and mxfp8.

nvfp4: U8 `weight` `[N, K/2]` holding two e2m1 codes per byte (high nibble first unless the layer says
`"hi_first": false`), F8 e4m3 block scales `weight_scale` (one per 16 inputs) and an fp32 per-tensor `weight_scale_2`;
optional `input_scale` (activation quantisation, unused by the dequant path) and the AWQ `pre_quant_scale` `[K]`
(stored weight = W / s per input column, so the dense weight multiplies it back). Rows and columns are padded to 16.

mxfp8: fp8 e4m3 `weight` and E8M0 (power-of-two exponent, bias 127) `weight_scale`, one per 32 inputs; padded to 32.

Both store their block scales in the cuBLAS block-scaling tile layout: the scale matrix is padded to a multiple of 128
rows and 4 columns and cut into 128×4 tiles in row-major tile order; inside a tile the scale of (row r, column c) sits
at offset (r % 32) * 16 + (r // 32) * 4 + c (the layout cuBLAS documents for block-scaled GEMMs).

Layouts read from real file headers and from the format description in comfy-kitchen (Apache-2.0), not copied from it;
checked on CPU against real files (nvfp4 vs the int8 copy of the same model: 9.5 % relative, the nvfp4 error level).
"""

from __future__ import annotations

from typing import Any

import torch

from graft_core.components.quant.spec import QuantBuffers

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
E2M1_MAX = 6.0
E4M3_MAX = 448.0


def _ceil(a: int, b: int) -> int:
    return -(-a // b)


def unswizzle(stored: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Block scales from the tiled layout back to `[rows, cols]`."""
    rb, cb = _ceil(rows, 128), _ceil(cols, 4)
    t = stored.reshape(rb, cb, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(rb * 128, cb * 4)
    return t[:rows, :cols]


def swizzle(scales: torch.Tensor) -> torch.Tensor:
    """`[rows, cols]` block scales into the tiled layout, shape `[ceil128(rows), ceil4(cols)]`."""
    rows, cols = scales.shape
    rb, cb = _ceil(rows, 128), _ceil(cols, 4)
    padded = torch.zeros((rb * 128, cb * 4), dtype=scales.dtype, device=scales.device)
    padded[:rows, :cols] = scales
    t = padded.reshape(rb, 4, 32, cb, 4).permute(0, 3, 2, 1, 4)
    return t.reshape(rb * 128, cb * 4)


def _scale_view(stored: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Tiled when the stored shape is the padded tile shape, else plain row-major `[rows, cols]`."""
    if stored.numel() == _ceil(rows, 128) * 128 * _ceil(cols, 4) * 4:
        return unswizzle(stored, rows, cols)
    return stored.reshape(rows, cols)


class Nvfp4Weight(QuantBuffers):
    fmt = "nvfp4"
    required = ("weight", "weight_scale", "weight_scale_2")
    optional = ("input_scale", "pre_quant_scale")

    hi_first = True

    @classmethod
    def logical_shape(cls, tensors, spec) -> tuple[int, int]:
        w = tensors["weight"]
        return int(w.shape[0]), int(w.shape[1]) * 2

    def configure(self, options) -> None:
        self.hi_first = bool(options.get("hi_first", True))

    def _dense_rotated(self, dtype: torch.dtype, device: Any = None) -> torch.Tensor:
        device = device if device is not None else self.weight.device
        q = self.weight.to(device=device).view(torch.uint8)
        rows, half = q.shape
        cols = half * 2
        hi, lo = (q >> 4).to(torch.long), (q & 0x0F).to(torch.long)
        codes = torch.stack((hi, lo) if self.hi_first else (lo, hi), dim=-1).reshape(rows, cols)
        lut = torch.tensor(E2M1, dtype=torch.float32, device=device)
        vals = lut[codes].reshape(rows, cols // 16, 16)
        blocks = _scale_view(self.weight_scale.to(device=device), rows, cols // 16).to(torch.float32)
        per_tensor = self.weight_scale_2.to(device=device, dtype=torch.float32).reshape(())
        w = (vals * (blocks * per_tensor).unsqueeze(-1)).reshape(rows, cols)[: self.shape[0], : self.shape[1]]
        pqs = getattr(self, "pre_quant_scale", None)
        if pqs is not None:
            w = w * pqs.to(device=device, dtype=torch.float32).reshape(1, -1)[:, : self.shape[1]]
        return w.to(dtype)

    @staticmethod
    def quantize(w: torch.Tensor, *, hi_first: bool = True) -> dict[str, torch.Tensor]:
        """Round-to-nearest nvfp4 with the per-tensor scale amax / (448 * 6); padded to 16 rows and columns."""
        w = w.to(torch.float32)
        n, k = w.shape
        w = torch.nn.functional.pad(w, (0, _ceil(k, 16) * 16 - k, 0, _ceil(n, 16) * 16 - n))
        rows, cols = w.shape
        per_tensor = (w.abs().amax() / (E4M3_MAX * E2M1_MAX)).clamp_min(torch.finfo(torch.float32).tiny)
        blocks = w.reshape(rows, cols // 16, 16)
        bscale = (blocks.abs().amax(-1) / E2M1_MAX / per_tensor).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
        total = bscale.to(torch.float32) * per_tensor
        scaled = blocks / torch.where(total == 0, torch.ones_like(total), total).unsqueeze(-1)
        lut = torch.tensor(E2M1[:8], dtype=torch.float32)
        mag = scaled.abs().clamp(max=E2M1_MAX)
        idx = (mag.unsqueeze(-1) - lut).abs().argmin(-1)  # nearest magnitude (ties to the lower code)
        codes = (idx + 8 * (scaled < 0).long() * (idx > 0).long()).reshape(rows, cols).to(torch.uint8)
        first, second = (codes[:, 0::2], codes[:, 1::2]) if hi_first else (codes[:, 1::2], codes[:, 0::2])
        packed = (first << 4) | second
        return {"weight": packed, "weight_scale": swizzle(bscale), "weight_scale_2": per_tensor.reshape(())}


class Mxfp8Weight(QuantBuffers):
    fmt = "mxfp8"
    required = ("weight", "weight_scale")
    optional = ("input_scale",)

    def _dense_rotated(self, dtype: torch.dtype, device: Any = None) -> torch.Tensor:
        device = device if device is not None else self.weight.device
        q = self.weight.to(device=device)
        rows, cols = q.shape
        e = _scale_view(self.weight_scale.to(device=device).view(torch.uint8), rows, cols // 32).to(torch.int32)
        scale = torch.where(e == 0, torch.zeros((), device=device), torch.exp2((e - 127).to(torch.float32)))
        w = (q.to(torch.float32).reshape(rows, cols // 32, 32) * scale.unsqueeze(-1)).reshape(rows, cols)
        return w[: self.shape[0], : self.shape[1]].to(dtype)

    @staticmethod
    def quantize(w: torch.Tensor) -> dict[str, torch.Tensor]:
        """mxfp8 with power-of-two block scales rounded up (every block fits e4m3); padded to 32."""
        w = w.to(torch.float32)
        n, k = w.shape
        w = torch.nn.functional.pad(w, (0, _ceil(k, 32) * 32 - k, 0, _ceil(n, 32) * 32 - n))
        rows, cols = w.shape
        blocks = w.reshape(rows, cols // 32, 32)
        amax = blocks.abs().amax(-1)
        e = torch.ceil(torch.log2((amax / E4M3_MAX).clamp_min(2.0 ** -126))).to(torch.int32) + 127
        e = torch.where(amax == 0, torch.zeros_like(e), e.clamp(1, 254))
        scale = torch.where(e == 0, torch.ones(()), torch.exp2((e - 127).to(torch.float32)))
        q = (blocks / scale.unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX).reshape(rows, cols).to(torch.float8_e4m3fn)
        return {"weight": q, "weight_scale": swizzle(e.to(torch.uint8))}
