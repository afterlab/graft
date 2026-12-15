"""GGML block dequantisers in torch, for every type gguf-py can decode.

Each function takes the raw blocks of one tensor ('uint8', shape '[n_blocks, type_size]') and returns the
decoded values as 'float32', shape '[n_blocks, block_size]'. The block layouts and the arithmetic follow the
reference decoder in gguf-py ('gguf/quants.py', MIT licence, the llama.cpp project; ggml's C code is the
upstream definition), expressed with torch ops so the work runs on the weight's own device. The operation
order is the reference's, so the results equal the numpy decoder bit for bit. Shift and lookup constants are int32 (an int64
constant would widen every decoded value of the call to int64).

`dequantize_tensor` decodes a whole tensor into its compute dtype a chunk of blocks at a time (`CHUNK_ELEMENTS` values),
writing each chunk into the preallocated output, so no temporary of the call grows with the weight: the dense output plus
at most `working_bytes()` (a FLUX.2 dev single-block projection, 340 M values, used to need several whole-weight int64 and
float32 temporaries, 2.5 GiB each).

The 'IQ*' lattice grids are the reference's tables: they are read from the installed gguf-py package, which
already ships them (expanded once per process and device), and the sign table is rebuilt from its rule (the
low seven bits plus an even-parity bit in bit 7).
"""

from __future__ import annotations

from collections.abc import Callable

import torch

QK_K = 256

_I32 = torch.int32


def _i(x: torch.Tensor) -> torch.Tensor:
    return x.to(_I32)


def _packed(x: torch.Tensor) -> torch.Tensor:
    """Bytes that can be reinterpreted as wider words: contiguous and starting on a 4-byte boundary (a column of a one-block
    chunk is contiguous but starts mid-block)."""
    if x.is_contiguous() and x.storage_offset() % 4 == 0 and all(s % 4 == 0 for s in x.stride()[:-1]):
        return x
    return x.clone(memory_format=torch.contiguous_format)


def _f16(x: torch.Tensor) -> torch.Tensor:
    """Two bytes per row (or any multiple) as float16, widened to float32."""
    return _packed(x).view(torch.float16).to(torch.float32)


def _u16(x: torch.Tensor) -> torch.Tensor:
    return _packed(x).view(torch.int16).to(_I32) & 0xFFFF


def _u32(x: torch.Tensor) -> torch.Tensor:
    return _packed(x).view(torch.int32).to(torch.int64) & 0xFFFFFFFF


def _split(blocks: torch.Tensor, *sizes: int) -> list[torch.Tensor]:
    out, at = [], 0
    for s in sizes:
        out.append(blocks[:, at : at + s])
        at += s
    out.append(blocks[:, at:])
    return out


# ---- legacy 32-wide types ------------------------------------------------------------------------------------------


def q4_0(blocks):
    d, qs = _split(blocks, 2)[:2]
    d = _f16(d)
    qs = _i(qs).reshape(-1, 1, 16) >> torch.tensor([0, 4], dtype=_I32, device=blocks.device).reshape(1, 2, 1)
    qs = (qs & 0x0F).reshape(-1, 32) - 8
    return d * qs.to(torch.float32)


def q4_1(blocks):
    d, m, qs = _split(blocks, 2, 2)[:3]
    d, m = _f16(d), _f16(m)
    qs = _i(qs).reshape(-1, 1, 16) >> torch.tensor([0, 4], dtype=_I32, device=blocks.device).reshape(1, 2, 1)
    qs = (qs & 0x0F).reshape(-1, 32).to(torch.float32)
    return d * qs + m


def _qh_bits(qh: torch.Tensor) -> torch.Tensor:
    """The 32 high bits of a Q5 block (a little-endian uint32), one per element."""
    bits = _u32(qh).reshape(-1, 1) >> torch.arange(32, device=qh.device, dtype=torch.int64).reshape(1, 32)
    return (bits & 1).to(_I32)


def q5_0(blocks):
    d, qh, qs = _split(blocks, 2, 4)[:3]
    d = _f16(d)
    qs = _i(qs).reshape(-1, 1, 16) >> torch.tensor([0, 4], dtype=_I32, device=blocks.device).reshape(1, 2, 1)
    qs = (qs & 0x0F).reshape(-1, 32) | (_qh_bits(qh) << 4)
    return d * (qs - 16).to(torch.float32)


def q5_1(blocks):
    d, m, qh, qs = _split(blocks, 2, 2, 4)[:4]
    d, m = _f16(d), _f16(m)
    qs = _i(qs).reshape(-1, 1, 16) >> torch.tensor([0, 4], dtype=_I32, device=blocks.device).reshape(1, 2, 1)
    qs = ((qs & 0x0F).reshape(-1, 32) | (_qh_bits(qh) << 4)).to(torch.float32)
    return d * qs + m


def q8_0(blocks):
    d, qs = _split(blocks, 2)[:2]
    return _f16(d) * qs.contiguous().view(torch.int8).to(torch.float32)


def iq4_nl(blocks):
    d, qs = _split(blocks, 2)[:2]
    qs = _i(qs).reshape(-1, 1, 16) >> torch.tensor([0, 4], dtype=_I32, device=blocks.device).reshape(1, 2, 1)
    q = (qs & 0x0F).reshape(-1, 32)
    return _f16(d) * _kvalues(IQ4_VALUES, blocks.device)[q].to(torch.float32)


IQ4_VALUES = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
E2M1_DOUBLED = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)


def _kvalues(values: tuple[int, ...], device) -> torch.Tensor:
    return torch.tensor(values, dtype=_I32, device=device)


# ---- K-quants (256-wide) -------------------------------------------------------------------------------------------


def _scale_min_k4(scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n = scales.shape[0]
    s = scales.contiguous().reshape(n, 3, 4)
    d, m, m_d = s[:, 0:1], s[:, 1:2], s[:, 2:3]
    sc = torch.cat([d & 0x3F, (m_d & 0x0F) | ((d >> 2) & 0x30)], dim=-1)
    mn = torch.cat([m & 0x3F, (m_d >> 4) | ((m >> 2) & 0x30)], dim=-1)
    return sc.reshape(n, 8), mn.reshape(n, 8)


def q2_k(blocks):
    n = blocks.shape[0]
    scales, qs, d, dmin = _split(blocks, QK_K // 16, QK_K // 4, 2)
    d, dmin = _f16(d), _f16(dmin)
    dl = (d * _i(scales & 0xF).to(torch.float32)).reshape(n, QK_K // 16, 1)
    ml = (dmin * _i(scales >> 4).to(torch.float32)).reshape(n, QK_K // 16, 1)
    q = (_i(qs).reshape(n, -1, 1, 32) >> torch.tensor([0, 2, 4, 6], dtype=_I32, device=blocks.device).reshape(1, 1, 4, 1)) & 3
    q = q.reshape(n, QK_K // 16, 16).to(torch.float32)
    return (dl * q - ml).reshape(n, -1)


def q3_k(blocks):
    n = blocks.shape[0]
    dev = blocks.device
    hmask, qs, scales, d = _split(blocks, QK_K // 8, QK_K // 4, 12)
    d = _f16(d)
    lscales, hscales = scales[:, :8], scales[:, 8:]
    lscales = (_i(lscales).reshape(n, 1, 8) >> torch.tensor([0, 4], dtype=_I32, device=dev).reshape(1, 2, 1)).reshape(n, 16)
    hscales = (_i(hscales).reshape(n, 1, 4) >> torch.tensor([0, 2, 4, 6], dtype=_I32, device=dev).reshape(1, 4, 1)).reshape(n, 16)
    sc = (lscales & 0x0F) | ((hscales & 0x03) << 4)
    sc = (sc - 32).to(torch.float32)
    dl = (d * sc).reshape(n, 16, 1)
    ql = _i(qs).reshape(n, -1, 1, 32) >> torch.tensor([0, 2, 4, 6], dtype=_I32, device=dev).reshape(1, 1, 4, 1)
    qh = _i(hmask).reshape(n, -1, 1, 32) >> torch.arange(8, dtype=_I32, device=dev).reshape(1, 1, 8, 1)
    ql = ql.reshape(n, 16, QK_K // 16) & 3
    qh = (qh.reshape(n, 16, QK_K // 16) & 1) ^ 1
    q = (ql - (qh << 2)).to(torch.float32)
    return (dl * q).reshape(n, QK_K)


def q4_k(blocks):
    n = blocks.shape[0]
    d, dmin, scales, qs = _split(blocks, 2, 2, 12)
    d, dmin = _f16(d), _f16(dmin)
    sc, m = _scale_min_k4(scales)
    d = (d * sc.to(torch.float32)).reshape(n, -1, 1)
    dm = (dmin * m.to(torch.float32)).reshape(n, -1, 1)
    q = _i(qs).reshape(n, -1, 1, 32) >> torch.tensor([0, 4], dtype=_I32, device=blocks.device).reshape(1, 1, 2, 1)
    q = (q & 0x0F).reshape(n, -1, 32).to(torch.float32)
    return (d * q - dm).reshape(n, QK_K)


def q5_k(blocks):
    n = blocks.shape[0]
    dev = blocks.device
    d, dmin, scales, qh, qs = _split(blocks, 2, 2, 12, QK_K // 8)
    d, dmin = _f16(d), _f16(dmin)
    sc, m = _scale_min_k4(scales)
    d = (d * sc.to(torch.float32)).reshape(n, -1, 1)
    dm = (dmin * m.to(torch.float32)).reshape(n, -1, 1)
    ql = _i(qs).reshape(n, -1, 1, 32) >> torch.tensor([0, 4], dtype=_I32, device=dev).reshape(1, 1, 2, 1)
    qh = _i(qh).reshape(n, -1, 1, 32) >> torch.arange(8, dtype=_I32, device=dev).reshape(1, 1, 8, 1)
    ql = (ql & 0x0F).reshape(n, -1, 32)
    qh = (qh & 1).reshape(n, -1, 32)
    q = (ql | (qh << 4)).to(torch.float32)
    return (d * q - dm).reshape(n, QK_K)


def q6_k(blocks):
    n = blocks.shape[0]
    dev = blocks.device
    ql, qh, scales, d = _split(blocks, QK_K // 2, QK_K // 4, QK_K // 16)
    sc = scales.contiguous().view(torch.int8).to(torch.float32)
    d = (_f16(d) * sc).reshape(n, QK_K // 16, 1)
    ql = _i(ql).reshape(n, -1, 1, 64) >> torch.tensor([0, 4], dtype=_I32, device=dev).reshape(1, 1, 2, 1)
    ql = (ql & 0x0F).reshape(n, -1, 32)
    qh = _i(qh).reshape(n, -1, 1, 32) >> torch.tensor([0, 2, 4, 6], dtype=_I32, device=dev).reshape(1, 1, 4, 1)
    qh = (qh & 0x03).reshape(n, -1, 32)
    q = ((ql | (qh << 4)) - 32).reshape(n, QK_K // 16, -1).to(torch.float32)
    return (d * q).reshape(n, QK_K)


# ---- ternary, microscaling and 4-bit non-linear ------------------------------------------------------------------


def tq1_0(blocks):
    n = blocks.shape[0]
    dev = blocks.device
    qs, qh, d = _split(blocks, (QK_K - 4 * QK_K // 64) // 5, QK_K // 64)
    d = _f16(d)
    pow5 = torch.tensor([1, 3, 9, 27, 81], dtype=_I32, device=dev).reshape(1, 1, 5, 1)
    pow4 = torch.tensor([1, 3, 9, 27], dtype=_I32, device=dev).reshape(1, 1, 4, 1)
    qs0 = ((_i(qs[:, :32]).reshape(n, -1, 1, 32) * pow5) & 0xFF).reshape(n, -1)
    qs1 = ((_i(qs[:, 32:]).reshape(n, -1, 1, 16) * pow5) & 0xFF).reshape(n, -1)
    qh = ((_i(qh).reshape(n, -1, 1, 4) * pow4) & 0xFF).reshape(n, -1)
    q = torch.cat([qs0, qs1, qh], dim=-1)
    q = ((q * 3) >> 8) - 1
    return d * q.to(torch.float32)


def tq2_0(blocks):
    n = blocks.shape[0]
    qs, d = _split(blocks, QK_K // 4)[:2]
    d = _f16(d)
    q = _i(qs).reshape(n, -1, 1, 32) >> torch.tensor([0, 2, 4, 6], dtype=_I32, device=blocks.device).reshape(1, 1, 4, 1)
    q = (q & 3).reshape(n, -1) - 1
    return d * q.to(torch.float32)


def _e8m0_half(x: torch.Tensor) -> torch.Tensor:
    x = _i(x)
    bits = torch.where(x < 2, torch.tensor(0x00200000, dtype=_I32, device=x.device) << x.clamp(max=1), (x - 1) << 23)
    return bits.view(torch.float32)


def mxfp4(blocks):
    n = blocks.shape[0]
    e, qs = _split(blocks, 1)[:2]
    d = _e8m0_half(e)
    q = _i(qs).reshape(n, 1, 16) >> torch.tensor([0, 4], dtype=_I32, device=blocks.device).reshape(1, 2, 1)
    q = (q & 0x0F).reshape(n, 32)
    return d * _kvalues(E2M1_DOUBLED, blocks.device)[q].to(torch.float32)


def _ue4m3_half(x: torch.Tensor) -> torch.Tensor:
    xi = _i(x)
    exp = (xi >> 3) & 0xF
    man = (xi & 0x7).to(torch.float32)
    raw = torch.where(exp == 0, man * 2**-9, (1.0 + man / 8.0) * torch.pow(2.0, (exp - 7).to(torch.float32)))
    return torch.where((xi == 0) | (xi == 0x7F), torch.zeros_like(raw), raw * 0.5)


def nvfp4(blocks):
    n = blocks.shape[0]
    d, qs = _split(blocks, 4)[:2]
    d = _ue4m3_half(d).reshape(n, 4, 1)
    qs = _i(qs).reshape(n, 4, 8)
    vals = torch.cat([qs & 0x0F, qs >> 4], dim=-1)
    vals = _kvalues(E2M1_DOUBLED, blocks.device)[vals].to(torch.float32)
    return (d * vals).reshape(n, 64)


def iq4_xs(blocks):
    n = blocks.shape[0]
    dev = blocks.device
    d, scales_h, scales_l, qs = _split(blocks, 2, 2, QK_K // 64)
    d = _f16(d)
    scales_h = _u16(scales_h)
    sl = (_i(scales_l).reshape(n, -1, 1) >> torch.tensor([0, 4], dtype=_I32, device=dev).reshape(1, 1, 2)).reshape(n, -1) & 0x0F
    sh = (scales_h.reshape(n, 1, -1) >> torch.tensor([2 * i for i in range(QK_K // 32)], dtype=_I32, device=dev).reshape(1, -1, 1))
    sh = sh.reshape(n, -1) & 0x03
    scales = (sl | (sh << 4)) - 32
    dl = (d * scales.to(torch.float32)).reshape(n, -1, 1)
    q = _i(qs).reshape(n, -1, 1, 16) >> torch.tensor([0, 4], dtype=_I32, device=dev).reshape(1, 1, 2, 1)
    q = (q.reshape(n, -1, 32)) & 0x0F
    return (dl * _kvalues(IQ4_VALUES, dev)[q].to(torch.float32)).reshape(n, -1)


# ---- IQ lattice types ----------------------------------------------------------------------------------------------

_grids: dict[tuple[str, str], torch.Tensor] = {}


def _grid(name: str, device) -> torch.Tensor:
    """The expanded lattice table of an IQ type, '[entries, width]' float32 (from gguf-py's packed tables)."""
    key = (name, str(device))
    grid = _grids.get(key)
    if grid is None:
        import gguf.quants as gq

        cls = getattr(gq, name)
        cls.init_grid()
        grid = torch.from_numpy(cls.grid.reshape(cls.grid_shape).copy()).to(device)
        _grids[key] = grid
    return grid


def _ksigns(device) -> torch.Tensor:
    """128 sign bytes: index plus an even-parity bit in bit 7."""
    i = torch.arange(128, dtype=_I32, device=device)
    parity = torch.zeros_like(i)
    for b in range(7):
        parity ^= (i >> b) & 1
    return i | (parity << 7)


def _signs_from_bytes(sign_bytes: torch.Tensor) -> torch.Tensor:
    """Sign bytes '[...]' -> '[..., 8]' of +1 / -1 (bit k set means negative)."""
    bits = (_i(sign_bytes).unsqueeze(-1) >> torch.arange(8, dtype=_I32, device=sign_bytes.device)) & 1
    return torch.where(bits == 0, 1.0, -1.0)


def iq2_xxs(blocks):
    n = blocks.shape[0]
    dev = blocks.device
    d, qs = _split(blocks, 2)[:2]
    d = _f16(d)
    qs = qs.reshape(n, -1, 8)  # 8 sub-blocks of 4 grid bytes plus a 4-byte word
    idx = _i(qs[..., :4])
    word = _u32(qs[..., 4:].contiguous()).reshape(n, -1)
    db = (d * (0.5 + (word >> 28).to(torch.float32)) * 0.25).reshape(n, -1, 1, 1)
    sidx = ((word.reshape(n, -1, 1) >> torch.tensor([0, 7, 14, 21], dtype=torch.int64, device=dev)) & 0x7F).to(torch.long)
    signs = _signs_from_bytes(_ksigns(dev)[sidx])
    grid = _grid("IQ2_XXS", dev)[idx.to(torch.long)].reshape(n, -1, 4, 8)
    return (db * grid * signs).reshape(n, -1)


def iq2_xs(blocks):
    n = blocks.shape[0]
    dev = blocks.device
    d, qs, scales = _split(blocks, 2, 2 * QK_K // 8)
    d = _f16(d)
    qs = _u16(qs)
    scales = ((_i(scales).reshape(n, -1, 1) >> torch.tensor([0, 4], dtype=_I32, device=dev).reshape(1, 1, 2)) & 0x0F).reshape(n, -1)
    db = (d * (0.5 + scales.to(torch.float32)) * 0.25).reshape(n, -1, 1, 1)
    signs = _signs_from_bytes(_ksigns(dev)[(qs >> 9).to(torch.long)]).reshape(n, -1, 2, 8)
    grid = _grid("IQ2_XS", dev)[(qs & 511).to(torch.long)].reshape(n, -1, 2, 8)
    return (db * grid * signs).reshape(n, -1)


def iq2_s(blocks):
    n = blocks.shape[0]
    dev = blocks.device
    d, qs, signs, qh, scales = _split(blocks, 2, QK_K // 8, QK_K // 8, QK_K // 32)
    d = _f16(d)
    scales = ((_i(scales).reshape(n, -1, 1) >> torch.tensor([0, 4], dtype=_I32, device=dev).reshape(1, 1, 2)) & 0x0F).reshape(n, -1)
    db = (d * (0.5 + scales.to(torch.float32)) * 0.25).reshape(n, -1, 1, 1)
    sg = _signs_from_bytes(signs).reshape(n, -1, 2, 8)
    hi = (_i(qh).reshape(n, -1, 1) >> torch.tensor([0, 2, 4, 6], dtype=_I32, device=dev).reshape(1, 1, 4)) & 3
    idx = _i(qs) | (hi.reshape(n, -1) << 8)
    grid = _grid("IQ2_S", dev)[idx.to(torch.long)].reshape(n, -1, 2, 8)
    return (db * grid * sg).reshape(n, -1)


def iq3_xxs(blocks):
    n = blocks.shape[0]
    dev = blocks.device
    d, qs, scales = _split(blocks, 2, QK_K // 4)
    d = _f16(d)
    word = _u32(scales.contiguous())  # [n, 8]
    db = (d * (0.5 + (word >> 28).to(torch.float32)) * 0.5).reshape(n, -1, 1, 1)
    sidx = ((word.reshape(n, -1, 1) >> torch.tensor([0, 7, 14, 21], dtype=torch.int64, device=dev)) & 0x7F).to(torch.long)
    signs = _signs_from_bytes(_ksigns(dev)[sidx])
    grid = _grid("IQ3_XXS", dev)[_i(qs).to(torch.long)].reshape(n, -1, 4, 8)
    return (db * grid * signs).reshape(n, -1)


def iq3_s(blocks):
    n = blocks.shape[0]
    dev = blocks.device
    d, qs, qh, signs, scales = _split(blocks, 2, QK_K // 4, QK_K // 32, QK_K // 8)
    d = _f16(d)
    scales = ((_i(scales).reshape(n, -1, 1) >> torch.tensor([0, 4], dtype=_I32, device=dev).reshape(1, 1, 2)) & 0x0F).reshape(n, -1)
    db = (d * (1 + 2 * scales).to(torch.float32)).reshape(n, -1, 1, 1)
    sg = _signs_from_bytes(signs).reshape(n, -1, 4, 8)
    hi = ((_i(qh).reshape(n, -1, 1) >> torch.arange(8, dtype=_I32, device=dev)) & 1).reshape(n, -1)
    idx = _i(qs) | (hi << 8)
    grid = _grid("IQ3_S", dev)[idx.to(torch.long)].reshape(n, -1, 4, 8)
    return (db * grid * sg).reshape(n, -1)


IQ1_DELTA = 0.125


def iq1_s(blocks):
    n = blocks.shape[0]
    dev = blocks.device
    d, qs, qh = _split(blocks, 2, QK_K // 8)
    d = _f16(d)
    qh = _u16(qh)  # [n, 8]
    dl = (d * (2 * ((qh >> 12) & 7) + 1).to(torch.float32)).reshape(n, -1, 1, 1)
    delta = torch.where((qh & 0x8000) == 0, IQ1_DELTA, -IQ1_DELTA).reshape(n, -1, 1, 1)
    hi = (qh.reshape(n, -1, 1) >> torch.tensor([0, 3, 6, 9], dtype=_I32, device=dev).reshape(1, 1, 4)) & 7
    idx = _i(qs) | (hi.reshape(n, -1) << 8)
    grid = _grid("IQ1_S", dev)[idx.to(torch.long)].reshape(n, -1, 4, 8)
    return (dl * (grid + delta)).reshape(n, -1)


def iq1_m(blocks):
    n = blocks.shape[0]
    dev = blocks.device
    qs, qh, scales = _split(blocks, QK_K // 8, QK_K // 16)
    scales = _u16(scales).reshape(n, 4)
    dbits = (scales & 0xF000) >> torch.tensor([12, 8, 4, 0], dtype=_I32, device=dev).reshape(1, 4)
    dbits = dbits[:, 0] | dbits[:, 1] | dbits[:, 2] | dbits[:, 3]
    d = dbits.to(torch.int16).contiguous().view(torch.float16).to(torch.float32).reshape(n, 1)
    sc = ((scales.reshape(n, -1, 1) >> torch.tensor([0, 3, 6, 9], dtype=_I32, device=dev).reshape(1, 1, 4)) & 7).reshape(n, -1)
    dl = (d * (2 * sc + 1).to(torch.float32)).reshape(n, -1, 2, 1, 1)
    qh = _i(qh).reshape(n, -1, 1) >> torch.tensor([0, 4], dtype=_I32, device=dev).reshape(1, 1, 2)
    idx = _i(qs) | ((qh & 0x07).reshape(n, -1) << 8)
    delta = torch.where((qh & 0x08) == 0, IQ1_DELTA, -IQ1_DELTA).reshape(n, -1, 2, 2, 1)
    grid = _grid("IQ1_S", dev)[idx.to(torch.long)].reshape(n, -1, 2, 2, 8)
    return (dl * (grid + delta)).reshape(n, -1)


# ---- registry ------------------------------------------------------------------------------------------------------

DEQUANTIZERS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "Q4_0": q4_0, "Q4_1": q4_1, "Q5_0": q5_0, "Q5_1": q5_1, "Q8_0": q8_0,
    "Q2_K": q2_k, "Q3_K": q3_k, "Q4_K": q4_k, "Q5_K": q5_k, "Q6_K": q6_k,
    "IQ1_S": iq1_s, "IQ1_M": iq1_m, "IQ2_XXS": iq2_xxs, "IQ2_XS": iq2_xs, "IQ2_S": iq2_s,
    "IQ3_XXS": iq3_xxs, "IQ3_S": iq3_s, "IQ4_NL": iq4_nl, "IQ4_XS": iq4_xs,
    "TQ1_0": tq1_0, "TQ2_0": tq2_0, "MXFP4": mxfp4, "NVFP4": nvfp4,
}


def dequantize_blocks(type_name: str, blocks: torch.Tensor) -> torch.Tensor:
    """'[n_blocks, type_size]' uint8 -> '[n_blocks, block_size]' float32."""
    return DEQUANTIZERS[type_name](blocks.contiguous())


CHUNK_ELEMENTS = 1 << 22  # decoded values per chunk of `dequantize_tensor`
_WORK_PER_VALUE = 48  # bytes of temporaries per decoded value of a chunk, all types (measured peak: 36 for Q3_K, int32 constants)


def working_bytes(chunk: int = CHUNK_ELEMENTS) -> int:
    """Upper bound of the temporaries `dequantize_tensor` holds besides its output."""
    return chunk * _WORK_PER_VALUE


def dequantize_tensor(raw: torch.Tensor, type_name: str, block_size: int, type_size: int, shape: tuple[int, ...],
                      dtype: torch.dtype, *, chunk: int = CHUNK_ELEMENTS) -> torch.Tensor:
    """A GGML tensor's raw bytes (any shape whose bytes are whole blocks) decoded into a new tensor of `shape` and `dtype`
    on the bytes' device, `chunk` values at a time (module docstring); equal to decoding it whole and casting."""
    fn = DEQUANTIZERS[type_name]
    blocks = raw.reshape(-1).view(torch.uint8).reshape(-1, type_size)
    n = blocks.shape[0]
    out = torch.empty((n, block_size), dtype=dtype, device=blocks.device)
    step = max(1, chunk // block_size)
    for a in range(0, n, step):
        b = min(n, a + step)
        out[a:b] = fn(blocks[a:b].contiguous())
    return out.reshape(shape)


def register_with_diffusers() -> None:
    """Teach diffusers' GGUF linear (its 'dequantize_functions' table) every type above. Idempotent."""
    import gguf
    from diffusers.quantizers.gguf import utils as du

    if _registered:
        return
    for name in DEQUANTIZERS:
        du.dequantize_functions[gguf.GGMLQuantizationType[name]] = _adapter(name)
    du.SUPPORTED_GGUF_QUANT_TYPES[:] = list(du.dequantize_functions.keys())
    _registered.append(True)


_registered: list[bool] = []


def _adapter(name: str) -> Callable:
    def fn(blocks, block_size, type_size, dtype=None):
        n = blocks.shape[0]
        return dequantize_tensor(blocks, name, block_size, type_size, (n, block_size), torch.float32 if dtype is None else dtype)

    return fn
