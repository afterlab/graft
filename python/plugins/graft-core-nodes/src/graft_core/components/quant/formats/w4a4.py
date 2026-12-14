"""ConvRot W4A4 (`convrot_w4a4`), dequant path: I8 `weight` `[N, K/2]` of signed nibbles (even column in the low nibble,
range -8..7), `weight_scale` per output row `[N]` or per group of 64 inputs `[N, K/64]`, ConvRot-rotated with
`convrot_groupsize` (default 256). An optional SVDQuant low-rank branch (`svdq_l1` `[r, K]`, `svdq_l2` `[N, r]`, or
their transposes) is added in the original basis. Layout from comfy-kitchen's description (Apache-2.0); no real file
has been checked yet (the low-rank orientation is inferred from the shapes).
"""

from __future__ import annotations

from typing import Any

import torch

from graft_core.components.quant.formats.int8 import rotate
from graft_core.components.quant.spec import QuantBuffers


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    b = packed.view(torch.uint8).to(torch.int32)
    lo, hi = b & 0x0F, b >> 4
    v = torch.stack((lo, hi), dim=-1).reshape(packed.shape[0], -1)
    return torch.where(v >= 8, v - 16, v)


def pack_int4(values: torch.Tensor) -> torch.Tensor:
    v = values.to(torch.int32) & 0x0F
    return (v[:, 0::2] | (v[:, 1::2] << 4)).to(torch.uint8).view(torch.int8)


class ConvRotW4A4Weight(QuantBuffers):
    fmt = "convrot_w4a4"
    required = ("weight", "weight_scale")
    optional = ("svdq_l1", "svdq_l2", "input_scale")

    @classmethod
    def logical_shape(cls, tensors, spec) -> tuple[int, int]:
        w = tensors["weight"]
        return int(w.shape[0]), int(w.shape[1]) * 2

    def _dense_rotated(self, dtype: torch.dtype, device: Any = None) -> torch.Tensor:
        device = device if device is not None else self.weight.device
        n, k = self.shape
        v = unpack_int4(self.weight.to(device)).to(torch.float32)
        s = self.weight_scale.to(device=device, dtype=torch.float32)
        if s.numel() == n:
            w = v * s.reshape(n, 1)
        else:
            g = k * n // s.numel()
            w = (v.reshape(n, k // g, g) * s.reshape(n, k // g, 1)).reshape(n, k)
        return w.to(dtype)

    def dense(self, dtype: torch.dtype, device: Any = None) -> torch.Tensor:
        w = self._dense_rotated(torch.float32, device)
        if self.convrot:
            w = rotate(w, self.convrot)
        l1, l2 = getattr(self, "svdq_l1", None), getattr(self, "svdq_l2", None)
        if l1 is not None and l2 is not None:
            a, b = l1.to(w.device, torch.float32), l2.to(w.device, torch.float32)
            n, k = self.shape
            w = w + (b @ a if (b.shape[0] == n and a.shape[-1] == k) else (a @ b).t())
        return w.to(dtype)

    @property
    def rotated_forward(self) -> bool:
        return getattr(self, "svdq_l1", None) is None

    @staticmethod
    def quantize(w: torch.Tensor, *, convrot: int | None = 256, group: int = 64) -> dict[str, torch.Tensor]:
        w = w.to(torch.float32)
        if convrot:
            w = rotate(w, convrot)
        n, k = w.shape
        blocks = w.reshape(n, k // group, group)
        s = (blocks.abs().amax(-1) / 7.0).clamp_min(torch.finfo(torch.float32).tiny)
        q = (blocks / s.unsqueeze(-1)).round().clamp(-7, 7).reshape(n, k)
        return {"weight": pack_int4(q), "weight_scale": s}
