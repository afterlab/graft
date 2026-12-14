"""int8 weights with one scale per output row (`int8_tensorwise` in file metadata, `weight_scale` F32 `[N, 1]` despite
the name), optionally ConvRot-rotated.

ConvRot (arXiv 2512.03673): the input dimension is split into groups of g (256 or 1024) and each group is multiplied by
the normalised regular Hadamard matrix H_g, the Kronecker power of the 4×4 regular Hadamard divided by sqrt(g). H_g is
symmetric and orthonormal (H_g·H_g = I), so the stored weight is W_rot = W·blockdiag(H)ᵀ, the online activation is
x·blockdiag(H), and x_rot·W_rotᵀ = x·Wᵀ. Implemented from that maths and the file layout.
"""

from __future__ import annotations

from typing import Any

import torch

from graft_core.components.quant.spec import QuantBuffers, QuantSpec

_H4 = ((1, 1, 1, -1), (1, 1, -1, 1), (1, -1, 1, 1), (-1, 1, 1, 1))
_hadamards: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


def hadamard(size: int, device: Any = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """The normalised regular Hadamard matrix of `size` (a power of 4)."""
    device = torch.device(device)
    key = (size, device, dtype)
    h = _hadamards.get(key)
    if h is None:
        if size < 4 or size & (size - 1) or (size.bit_length() - 1) % 2:
            raise ValueError(f"a regular Hadamard rotation needs a power-of-4 group, got {size}")
        h4 = torch.tensor(_H4, dtype=torch.float64)
        h = h4
        while h.shape[0] < size:
            h = torch.kron(h, h4)
        h = (h / size ** 0.5).to(device=device, dtype=dtype)
        _hadamards[key] = h
    return h


def rotate(x: torch.Tensor, group: int) -> torch.Tensor:
    """x·blockdiag(H_group) over the last dimension (its own inverse)."""
    k = x.shape[-1]
    if k % group:
        raise ValueError(f"last dimension {k} is not a multiple of the rotation group {group}")
    h = hadamard(group, x.device, x.dtype if x.is_floating_point() else torch.float32)
    return (x.reshape(*x.shape[:-1], k // group, group) @ h).reshape(x.shape)


class Int8Weight(QuantBuffers):
    fmt = "int8_rowwise"
    required = ("weight", "weight_scale")
    optional = ("input_scale",)

    def _scale(self, device) -> torch.Tensor:
        s = self.weight_scale.to(device=device, dtype=torch.float32)
        return s.reshape(-1, 1) if s.numel() > 1 else s.reshape(())

    def _dense_rotated(self, dtype: torch.dtype, device: Any = None) -> torch.Tensor:
        device = device if device is not None else self.weight.device
        work = dtype if dtype in (torch.bfloat16, torch.float16) else torch.float32  # int8 is exact in both
        return (self.weight.to(device=device).to(work) * self._scale(device).to(work)).to(dtype)

    def rows(self, index: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        index = index.to(self.weight.device)
        s = self.weight_scale.to(torch.float32)
        s = s.reshape(-1, 1)[index] if s.numel() > 1 else s.reshape(())
        r = self.weight[index].to(torch.float32) * s
        if self.convrot:
            r = rotate(r, self.convrot)
        return r.to(dtype)

    @staticmethod
    def quantize(w: torch.Tensor, *, convrot: int | None = None) -> dict[str, torch.Tensor]:
        """Round-to-nearest per-row int8 (symmetric, ±127), rotating first when `convrot` is given."""
        w = w.to(torch.float32)
        if convrot:
            w = rotate(w, convrot)
        scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(torch.finfo(torch.float32).tiny)
        q = torch.round(w / scale).clamp_(-127, 127).to(torch.int8)
        return {"weight": q, "weight_scale": scale}


def int8_spec(convrot: int | None, source: str, **kw) -> QuantSpec:
    return QuantSpec("int8_convrot" if convrot else "int8_rowwise", convrot=convrot or None, bits=8, source=source, **kw)
