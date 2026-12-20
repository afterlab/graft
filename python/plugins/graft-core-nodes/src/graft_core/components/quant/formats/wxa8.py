"""Grouped low-bit weights with int8 activations: `asym_w4a8_int8` / `w4a8_int8`, `w3a8_int8`, `w5a8_int8`, `w6a8_int8`.

Storage (one contract for every width, the bit depth read from the row width): I8 `weight` `[N, K*bits/8]` made of
bit planes, `weight_s_rel` (F8 or F32, one relative scale per group of g inputs, `[N, K/g]`), `weight_s_channel`
F32 `[N]`, an optional `weight_codebook` (16 levels at 4 bits, 8 at 3 bits) and an optional `weight_correction`
`[K/g, N]` (the asymmetric offset per group).

- 4 bits: a K/2-byte plane of nibbles, even column in the low nibble.
- 6 bits: the nibble plane, then a K/4-byte plane of each code's top two bits (column c in byte c//4 at bit 2*(c%4)).
- 5 bits: the nibble plane, then a K/8-byte plane of each code's top bit (column c in byte c//8 at bit c%8).
- 3 bits: a K/4-byte plane of the low two bits, then the K/8-byte plane of the top bit.

Levels: codebook[code] when a codebook is stored, else uniform code - 2^(bits-1). Decode: level * s_rel, rounded and
clamped to the int8 grid [-127, 127], times s_channel, plus the correction; the result is the ConvRot-rotated weight
(group `convrot_groupsize`, default 256), which `dense` rotates back.

The storage contract follows comfy-kitchen's description of it (Apache-2.0); the code is written from that description.
"""

from __future__ import annotations

from typing import Any

import torch

from graft_core.components.quant.formats.int8 import Int8Weight, rotate
from graft_core.components.quant.spec import QuantBuffers, UnsupportedFormat

_DECODE_WEIGHTS = 16 * 1024 * 1024  # weights decoded to int8 in one band


def _unplane(packed: torch.Tensor, k: int, width: int) -> torch.Tensor:
    """`[N, k*width/8]` bytes -> `[N, k]` codes of `width` bits (column c: byte c // (8/width), bit width*(c % (8/width)))."""
    per = 8 // width
    mask = (1 << width) - 1
    parts = [(packed >> (width * j)) & mask for j in range(per)]
    return torch.stack(parts, dim=-1).reshape(packed.shape[0], k)


def _plane(codes: torch.Tensor, shift: int, width: int) -> torch.Tensor:
    per = 8 // width
    mask = (1 << width) - 1
    out = torch.zeros((codes.shape[0], codes.shape[1] // per), dtype=torch.int32, device=codes.device)
    for j in range(per):
        out |= ((codes[:, j::per] >> shift) & mask) << (width * j)
    return out


def unpack_codes(qdata: torch.Tensor, k: int, bits: int) -> torch.Tensor:
    b = qdata.view(torch.uint8).to(torch.int32)
    if bits == 3:
        return _unplane(b[:, : k // 4], k, 2) | (_unplane(b[:, k // 4:], k, 1) << 2)
    codes = _unplane(b[:, : k // 2], k, 4)
    if bits == 5:
        codes |= _unplane(b[:, k // 2:], k, 1) << 4
    elif bits == 6:
        codes |= _unplane(b[:, k // 2:], k, 2) << 4
    return codes


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    codes = codes.to(torch.int32)
    if bits == 3:
        planes = [_plane(codes, 0, 2), _plane(codes, 2, 1)]
    else:
        planes = [_plane(codes, 0, 4)]
        if bits == 5:
            planes.append(_plane(codes, 4, 1))
        elif bits == 6:
            planes.append(_plane(codes, 4, 2))
    return torch.cat(planes, dim=1).to(torch.uint8).view(torch.int8)


def geometry(packed_cols: int, k: int) -> int:
    """Bits per code from the packed row width and the logical input size."""
    if k <= 0 or (packed_cols * 8) % k:
        raise UnsupportedFormat(f"packed row width {packed_cols} does not fit K={k} at 3, 4, 5 or 6 bits")
    bits = packed_cols * 8 // k
    if bits not in (3, 4, 5, 6):
        raise UnsupportedFormat(f"packed row width {packed_cols} gives {bits} bits for K={k} (3, 4, 5 or 6 expected)")
    return bits


class WxA8Weight(QuantBuffers):
    fmt = "w4a8"
    required = ("weight", "weight_s_rel", "weight_s_channel")
    optional = ("weight_codebook", "weight_correction", "input_scale")

    @classmethod
    def logical_shape(cls, tensors, spec) -> tuple[int, int]:
        w = tensors["weight"]
        if not spec.bits:
            raise UnsupportedFormat(f"{spec.fmt}: bit width unknown")
        return int(w.shape[0]), int(w.shape[1]) * 8 // spec.bits

    @property
    def bits(self) -> int:
        return geometry(self.weight.shape[1], self.shape[1])

    @property
    def group_size(self) -> int:
        return self.shape[1] // self.weight_s_rel.shape[1]

    def _dense_rotated(self, dtype: torch.dtype, device: Any = None) -> torch.Tensor:
        device = device if device is not None else self.weight.device
        n, k = self.shape
        bits, g = self.bits, self.group_size
        codes = unpack_codes(self.weight.to(device), k, bits)
        book = getattr(self, "weight_codebook", None)
        if book is not None:
            levels = book.to(device=device, dtype=torch.float32)[codes.long()]
        else:
            levels = codes.to(torch.float32) - float(1 << (bits - 1))
        s_rel = self.weight_s_rel.to(device=device, dtype=torch.float32)
        grid = (levels.reshape(n, k // g, g) * s_rel.unsqueeze(-1)).round_().clamp_(-127, 127)
        w = grid * self.weight_s_channel.to(device=device, dtype=torch.float32).reshape(n, 1, 1)
        corr = getattr(self, "weight_correction", None)
        if corr is not None:
            w = w + corr.to(device=device, dtype=torch.float32).t().unsqueeze(-1)
        return w.reshape(n, k).to(dtype)

    @torch.compiler.disable
    def decode_int8(self, device: Any = None, *, work: Any = None) -> DecodedInt8Weight:
        """The int8 grid of the stored basis (what `_dense_rotated` builds before the channel scale), kept as int8 so the
        layer runs on `torch._int_mm` with 8-bit storage; the asymmetric correction stays a small side tensor. Decoded a
        band of rows at a time: the codes and levels in between are 4 to 8 bytes per weight. `work`: the device the bands are
        decoded on (default `device`); every step is exact or rounds once, so each device gives the same bytes."""
        device = self.weight.device if device is None else torch.device(device)
        work = device if work is None else torch.device(work)
        n, k = self.shape
        bits, g = self.bits, self.group_size
        book = getattr(self, "weight_codebook", None)
        book = None if book is None else book.to(device=work, dtype=torch.float32)
        grid = torch.empty((n, k), dtype=torch.int8, device=device)
        rows = max(1, _DECODE_WEIGHTS // k)
        for lo in range(0, n, rows):
            codes = unpack_codes(self.weight[lo:lo + rows].to(work), k, bits)
            levels = codes.to(torch.float32) - float(1 << (bits - 1)) if book is None else book[codes]
            s_rel = self.weight_s_rel[lo:lo + rows].to(device=work, dtype=torch.float32)
            band = levels.reshape(-1, k // g, g).mul_(s_rel.unsqueeze(-1)).round_().clamp_(-127, 127)
            grid[lo:lo + rows] = band.reshape(-1, k).to(torch.int8).to(device)
        scale = self.weight_s_channel.to(device=device, dtype=torch.float32).reshape(n, 1)
        tensors = {"weight": grid, "weight_scale": scale}
        for name in ("weight_correction", "input_scale"):
            if getattr(self, name, None) is not None:
                tensors[name] = getattr(self, name).to(device)
        return DecodedInt8Weight(self.spec, self.shape, tensors)

    @staticmethod
    def quantize(w: torch.Tensor, *, bits: int = 4, group_size: int = 16, convrot: int | None = 256,
                 codebook: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Round-to-nearest writer for the tiny round trip (not the calibrated upstream quantiser): rotate, int8 grid
        per row (s_channel = amax / 127), then per-group codes with a stored fp8 s_rel."""
        w = w.to(torch.float32)
        if convrot:
            w = rotate(w, convrot)
        n, k = w.shape
        s_channel = (w.abs().amax(1) / 127.0).clamp_min(torch.finfo(torch.float32).tiny)
        grid = (w / s_channel[:, None]).reshape(n, k // group_size, group_size)
        if codebook is None and bits == 4:
            codebook = torch.linspace(-1.0, 1.0, 16)
        if codebook is not None:
            top = codebook.abs().max()
            s_rel = (grid.abs().amax(-1) / top).clamp_min(1e-3).to(torch.float8_e4m3fn)
            normed = grid / s_rel.to(torch.float32).unsqueeze(-1)
            codes = (normed.unsqueeze(-1) - codebook).abs().argmin(-1)
        else:
            half = (1 << (bits - 1)) - 1
            s_rel = (grid.abs().amax(-1) / half).clamp_min(1e-3).to(torch.float8_e4m3fn)
            codes = (grid / s_rel.to(torch.float32).unsqueeze(-1)).round().clamp(-half, half) + (1 << (bits - 1))
        out = {"weight": pack_codes(codes.reshape(n, k), bits), "weight_s_rel": s_rel, "weight_s_channel": s_channel}
        if codebook is not None:
            out["weight_codebook"] = codebook.to(torch.float32)
        return out


class DecodedInt8Weight(Int8Weight):
    """A w*a8 weight decoded to int8 at load: int8 grid, per-row channel scale, optional per-group correction [K/g, N]."""

    optional = ("input_scale", "weight_correction")

    def _dense_rotated(self, dtype: torch.dtype, device: Any = None) -> torch.Tensor:
        w = super()._dense_rotated(torch.float32, device)
        corr = getattr(self, "weight_correction", None)
        if corr is not None:
            n, k = self.shape
            groups = corr.shape[0]
            w = (w.reshape(n, groups, k // groups) + corr.to(device=w.device, dtype=torch.float32).t().unsqueeze(-1)).reshape(n, k)
        return w.to(dtype)
