"""CPU noise with an explicit generator (worker-protocol.md §9). One generator per batch, items drawn
in order; `start_index = i` draws and discards i items' worth first, so item i alone equals slice i
of the full batch bit for bit."""

from __future__ import annotations

import math
from typing import Any

import graft as g


def generator(torch: Any, seed: int) -> Any:
    return torch.Generator(device="cpu").manual_seed(int(seed))


def noise(torch: Any, seed: int, shape: tuple[int, ...], *, start_index: int = 0, dtype: Any = None, device: Any = None) -> Any:
    """float32 `randn` of `shape` ([B, ...]) from a fresh CPU generator, then moved to `device`.

    PyTorch's CPU normal sampler fills 16 values at a time, so replaying an item after a discard is
    bit-exact only when one item's element count is a multiple of 16 (every latent and RGB image whose
    sides are multiples of 8 qualifies); anything else is refused rather than silently different."""
    if torch is None:
        raise g.Dependency("noise needs torch, which this environment does not have")
    if start_index < 0:
        raise g.UserError("start_index must be >= 0")
    gen = generator(torch, seed)
    if start_index:
        per_item = math.prod(shape[1:])
        if per_item % 16:
            raise g.UserError(f"cannot replay item {start_index}: {per_item} values per item is not a multiple of 16")
        torch.randn((start_index * per_item,), generator=gen, dtype=torch.float32)
    out = torch.randn(shape, generator=gen, dtype=torch.float32)
    return out.to(device=device, dtype=dtype or torch.float32) if (device is not None or dtype is not None) else out
