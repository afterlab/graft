"""Floating-point downcasts shared by every writer: seeded stochastic rounding (Gupta et al. 2015, "Deep Learning with
Limited Numerical Precision") into fp8 e4m3fn / e5m2, bf16 or fp16.

Stochastic rounding adds uniform noise below the target mantissa and truncates, so the rounding is unbiased and small
deltas (a weak LoRA baked into an fp8 weight) survive in expectation instead of rounding to the nearest value every
time. The noise comes from one generator seeded per key (`key_seed`), so the same key and seed give the same bytes.
Subnormals are handled by clamping the exponent at the format's smallest normal exponent (the spacing there is fixed);
values beyond the largest finite value saturate. Large tensors are processed in slices of `slice_elems` elements.
"""

from __future__ import annotations

import zlib

import torch

# dtype -> (mantissa bits, smallest normal exponent, largest finite value)
_FORMATS = {
    torch.float8_e4m3fn: (3, -6, 448.0),
    torch.float8_e5m2: (2, -14, 57344.0),
    torch.bfloat16: (7, -126, float(torch.finfo(torch.bfloat16).max)),
    torch.float16: (10, -14, 65504.0),
}


def key_seed(key: str, seed: int = 0) -> int:
    """A stable 63-bit seed for one tensor key (crc32 of the key mixed with `seed`)."""
    return (zlib.crc32(key.encode("utf-8")) ^ (int(seed) * 0x9E3779B1)) & 0x7FFF_FFFF_FFFF_FFFF


def stochastic_downcast(x: torch.Tensor, dtype: torch.dtype, *, seed: int | None = None, key: str | None = None,
                        slice_elems: int = 1 << 24) -> torch.Tensor:
    """`x` rounded stochastically into `dtype` (fp8 e4m3fn / e5m2, bf16, fp16); the seed is `key_seed(key, seed)`
    when a key is given, else `seed` (0 when neither)."""
    if dtype not in _FORMATS:
        raise ValueError(f"stochastic rounding into {dtype} is not supported")
    mbits, emin, vmax = _FORMATS[dtype]
    s = key_seed(key, seed or 0) if key is not None else int(seed or 0)
    gen = torch.Generator(device=x.device).manual_seed(s)
    flat = x.reshape(-1)
    out = torch.empty(flat.shape, dtype=dtype, device=x.device)
    for start in range(0, flat.numel(), slice_elems):
        part = flat[start:start + slice_elems].to(torch.float32)
        mag = part.abs()
        exp = torch.floor(torch.log2(mag.clamp_min(torch.finfo(torch.float32).tiny))).clamp_min(emin)
        ulp = torch.exp2(exp - mbits)
        noise = torch.rand(part.shape, generator=gen, device=part.device, dtype=torch.float32)
        q = (torch.floor(mag / ulp + noise) * ulp).clamp_max(vmax)
        out[start:start + slice_elems] = (torch.sign(part) * q).to(dtype)
    return out.reshape(x.shape)


def nearest_downcast(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Round-to-nearest-even into `dtype`, saturating at its largest finite value."""
    if dtype in _FORMATS:
        vmax = _FORMATS[dtype][2]
        return x.to(torch.float32).clamp(-vmax, vmax).to(dtype)
    return x.to(dtype)
