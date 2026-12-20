"""Weights in the form torch's own 4-bit CUDA kernel reads (`torch._weight_int4pack_mm`), made from GGUF blocks.

The kernel takes codes 0..15 with a factor and an offset for every group of weights in a row: value = (code - 8) * factor +
offset. The activations stay in bf16, so a layer is as exact as its unpacked bf16 weight, and one call multiplies a single token
in a fifth of the time of the int8 route.

- `int4`: a Q4_0, Q4_1 or Q4_K block already is such groups of 32 (Q4_K: eight of them), so the codes stay as they are and only
  the factors and offsets change, from what the block computes in float32 to bf16.
- `int4x2`: every other type as 8-bit numbers q with value = q * scale, each split into two 4-bit halves that stand side by side
  as a layer of twice the width (the input is given twice): 16 * (high - 8) + (low - 8) + 8 = q. One scale for `WIDE` weights. The
  int8 route is not used for GGUF files: it rounds the activations to 8 bits per token, and Qwen3.5's feed-forward layers then
  come out 5 to 30 % off.

The kernel takes its time per token, so a call with many tokens (`KERNEL_BITS`) unpacks the weight on the device and runs one dense
matmul.

`weight` is int32 `[N/8, K/32, 32, 1]`: tiles of 8 rows, and in each row of a tile 32 codes in the order (column % 8,
column // 8), two to a byte with the first in the low half (the layout `torch._convert_weight_to_int4pack` gives with 2 inner tiles;
dev `graft_core_dev.tiny.int4_gpu_proof` compares the two on the card). `qparams` is bf16 `[K/group, N, 2]`. N is filled up to a
multiple of 8.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from graft_core.components.quant import ggml
from graft_core.components.quant.spec import QuantBuffers, QuantSpec, UnsupportedFormat

GROUP = 32  # columns of a tile, and weights that share a factor and an offset in the 4-bit GGML types
WIDE = 128  # weights that share a scale when a type is written as 8-bit numbers (32 of them in a layer of less than SMALL weights)
SMALL = 8 << 20
TILE = 8  # rows packed together
KERNEL_BITS = 1024  # tokens of a call times bits of a weight up to which the kernel is faster than unpacking the weight (measured)
BAND = 4 << 20  # weights packed or unpacked at once
PACKABLE = ("Q4_0", "Q4_1", "Q4_K")  # GGML types whose blocks are groups of 32 evenly spaced 4-bit weights


def pack(codes: torch.Tensor) -> torch.Tensor:
    """Codes 0..15 `[N, K]` (uint8, N a multiple of 8, K of 32) as the packed int32 tiles."""
    n, k = codes.shape
    c = codes.reshape(n // TILE, TILE, k // GROUP, 4, 8).permute(0, 2, 1, 4, 3).reshape(n // TILE, k // GROUP, GROUP * TILE // 2, 2)
    return (c[..., 0] | (c[..., 1] << 4)).contiguous().view(torch.int32).unsqueeze(-1)


def unpack(weight: torch.Tensor) -> torch.Tensor:
    """The codes `[N, K]` (uint8) of packed tiles."""
    tiles, groups = weight.shape[:2]
    b = weight.reshape(tiles, groups, GROUP).contiguous().view(torch.uint8)
    c = torch.stack((b & 15, b >> 4), dim=-1).reshape(tiles, groups, TILE, 8, 4)
    return c.permute(0, 2, 1, 4, 3).reshape(tiles * TILE, groups * GROUP)


def ggml_groups(blocks: torch.Tensor, kind: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Raw blocks `[N, bytes]` of a `PACKABLE` type as codes `[N, G, 32]` (uint8), factors and offsets `[N, G]` (float32) with
    value = (code - 8) * factor + offset."""
    n = blocks.shape[0]
    if kind == "Q4_K":
        b = blocks.reshape(-1, 144)
        d, dmin = ggml._f16(b[:, :2]), ggml._f16(b[:, 2:4])
        scale, low = ggml._scale_min_k4(b[:, 4:16])
        q = b[:, 16:].reshape(-1, 4, 1, 32)
        codes = torch.cat((q & 15, q >> 4), dim=2)
        factor = d * scale.to(torch.float32)
        offset = 8 * factor - dmin * low.to(torch.float32)
    elif kind in ("Q4_0", "Q4_1"):
        head = 2 if kind == "Q4_0" else 4
        b = blocks.reshape(-1, head + 16)
        q = b[:, head:]
        codes = torch.cat((q & 15, q >> 4), dim=1)
        factor = ggml._f16(b[:, :2])
        offset = torch.zeros_like(factor) if kind == "Q4_0" else ggml._f16(b[:, 2:4]) + 8 * factor
    else:
        raise UnsupportedFormat(f"{kind} blocks are not groups of 32 evenly spaced 4-bit weights")
    return codes.reshape(n, -1, GROUP), factor.reshape(n, -1), offset.reshape(n, -1)


def halves(dense: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Weights `[N, K]` (float32) as 8-bit numbers with a scale per `group`, in the two halves: codes `[N, 2K]`, factors and offsets
    `[N, 2K/group]`. The scale is rounded to bf16 first, so that the halves fit each other exactly."""
    n, k = dense.shape
    w = dense.reshape(n, k // group, group)
    scale = (w.abs().amax(dim=-1) / 127).clamp_min(torch.finfo(torch.float32).tiny).to(torch.bfloat16).to(torch.float32)
    q = torch.round(w / scale.unsqueeze(-1)).clamp_(-128, 127).to(torch.int16).add_(128).to(torch.uint8).reshape(n, k)
    return torch.cat((q >> 4, q & 15), dim=1), torch.cat((16 * scale, scale), dim=1), torch.cat((torch.zeros_like(scale), 8 * scale), dim=1)


class Int4Weight(QuantBuffers):
    fmt = "int4"
    required = ("weight", "qparams")

    @classmethod
    def logical_shape(cls, tensors, spec) -> tuple[int, int]:
        w = tensors["weight"]
        return int(w.shape[0]) * TILE, int(w.shape[1]) * GROUP * 4 // spec.bits

    @classmethod
    def from_ggml(cls, raw: torch.Tensor, kind: str, block: int, size: int, *, device: Any, work: Any,
                  columns: torch.Tensor | None = None) -> Int4Weight:
        """The weight of raw GGML rows `[N, bytes]` (`size` bytes for `block` weights), on `device`, repacked on `work` a band of rows
        at a time. `columns`: the order to put the groups of 32 columns in."""
        n, k = raw.shape[0], raw.shape[1] // size * block
        if k % GROUP:
            raise UnsupportedFormat(f"a weight of {k} columns does not fit the 4-bit kernel (a multiple of {GROUP} does)")
        columns = None if columns is None else columns.to(work)
        if kind in PACKABLE:
            spec = QuantSpec("int4", group_size=GROUP, bits=4, source="gguf")
        else:
            spec = QuantSpec("int4x2", group_size=GROUP if k % WIDE or n * k < SMALL else WIDE, bits=8, source="gguf")
        wide, tiles = k * spec.bits // 4, -(-n // TILE)
        weight = torch.empty((tiles, wide // GROUP, GROUP, 1), dtype=torch.int32, device=device)
        qparams = torch.zeros((wide // spec.group_size, tiles * TILE, 2), dtype=torch.bfloat16, device=device)
        rows = max(1, BAND // (k * TILE)) * TILE
        for lo in range(0, n, rows):
            part = raw[lo:lo + rows].to(work)
            hi = lo + part.shape[0]
            if spec.bits == 4:
                codes, factor, offset = ggml_groups(part, kind)
                if columns is not None:
                    codes, factor, offset = codes[:, columns], factor[:, columns], offset[:, columns]
                codes = codes.reshape(hi - lo, k)
            else:
                dense = ggml.dequantize_tensor(part, kind, block, size, (hi - lo, k), torch.float32)
                if columns is not None:
                    dense = dense.reshape(hi - lo, -1, GROUP)[:, columns].reshape(hi - lo, k)
                codes, factor, offset = halves(dense, spec.group_size)
            weight[lo // TILE:(hi + TILE - 1) // TILE] = pack(F.pad(codes, (0, 0, 0, -hi % TILE))).to(device)
            qparams[:, lo:hi] = torch.stack((factor, offset), dim=-1).transpose(0, 1).to(torch.bfloat16).to(device)
        return cls(spec, (n, k), {"weight": weight, "qparams": qparams})

    def matmul(self, x: torch.Tensor) -> torch.Tensor:
        """`x` `[M, K]` (bf16, on a CUDA device) times the weight: through the kernel, or unpacked when that is faster."""
        if x.shape[0] * self.spec.bits > KERNEL_BITS:
            return F.linear(x, self.dense(x.dtype, x.device))
        if self.spec.bits == 8:
            x = torch.cat((x, x), dim=-1)
        return torch._weight_int4pack_mm(x, self.weight, self.spec.group_size, self.qparams)[:, :self.shape[0]]

    def dense(self, dtype: torch.dtype, device: Any = None) -> torch.Tensor:
        return self._dense_rotated(dtype, device)  # no rotation to undo, so no float32 copy of the whole weight

    def _dense_rotated(self, dtype: torch.dtype, device: Any = None) -> torch.Tensor:
        device = self.weight.device if device is None else torch.device(device)
        n, k = self.shape
        group, double = self.spec.group_size, self.spec.bits == 8
        out = torch.empty((n, k), dtype=dtype, device=device)
        rows = max(1, BAND // (k * TILE)) * TILE
        for lo in range(0, n, rows):
            hi = min(n, lo + rows)
            codes = unpack(self.weight[lo // TILE:(hi + TILE - 1) // TILE].to(device))[:hi - lo]
            q = self.qparams[:, lo:hi].to(device=device, dtype=torch.float32).transpose(0, 1).unsqueeze(-1)
            if double:  # the low half's factor is the scale of the 8-bit number
                value = ((codes[:, :k] << 4) | codes[:, k:]).reshape(hi - lo, k // group, group).to(torch.float32).sub_(128)
                value.mul_(q[:, k // group:, 0])
            else:
                value = torch.addcmul(q[:, :, 1], codes.reshape(hi - lo, k // group, group).to(torch.float32).sub_(8), q[:, :, 0])
            out[lo:hi] = value.reshape(hi - lo, k)
        return out
