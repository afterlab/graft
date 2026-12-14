"""Running Demucs over a clip: segments with a triangular cross-fade, random shifts, and bags of models.

The same procedure as upstream's apply_model (single process, no thread pool, seeded shifts), written for Graft's cancel checks."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch.nn import functional as F

from .utils import center_trim


class TensorChunk:
    def __init__(self, tensor: torch.Tensor, offset: int = 0, length: int | None = None):
        total = tensor.shape[-1]
        length = total - offset if length is None else min(total - offset, length)
        self.tensor, self.offset, self.length = tensor, offset, length

    @property
    def shape(self):
        return [*self.tensor.shape[:-1], self.length]

    def padded(self, target_length: int) -> torch.Tensor:
        delta = target_length - self.length
        total = self.tensor.shape[-1]
        start = self.offset - delta // 2
        end = start + target_length
        lo, hi = max(0, start), min(total, end)
        out = F.pad(self.tensor[..., lo:hi], (lo - start, end - hi))
        assert out.shape[-1] == target_length
        return out


def _apply_single(model, mix: TensorChunk, *, shifts: int, split: bool, overlap: float, transition_power: float, segment: float,
                  gen: torch.Generator, device, cancel: Callable[[], None]) -> torch.Tensor:
    batch, channels, length = mix.shape
    if shifts:
        max_shift = int(0.5 * model.samplerate)
        padded = TensorChunk(mix.tensor, mix.offset, mix.length).padded(length + 2 * max_shift)
        out = 0.0
        for _ in range(shifts):
            offset = int(torch.randint(0, max_shift, (1,), generator=gen).item())
            shifted = TensorChunk(padded, offset, length + max_shift - offset)
            res = _apply_single(model, shifted, shifts=0, split=split, overlap=overlap, transition_power=transition_power,
                                segment=segment, gen=gen, device=device, cancel=cancel)
            out = out + res[..., max_shift - offset : max_shift - offset + length]
        return out / shifts
    if split:
        seg = int(model.samplerate * segment)
        stride = int((1 - overlap) * seg)
        out = torch.zeros(batch, len(model.sources), channels, length, device=device)
        total = torch.zeros(length, device=device)
        weight = torch.cat([torch.arange(1, seg // 2 + 1), torch.arange(seg - seg // 2, 0, -1)]).to(device)
        weight = (weight / weight.max()) ** transition_power
        for offset in range(0, length, stride):
            cancel()
            chunk = TensorChunk(mix.tensor, mix.offset + offset, min(seg, length - offset))
            part = _apply_single(model, chunk, shifts=0, split=False, overlap=overlap, transition_power=transition_power,
                                 segment=segment, gen=gen, device=device, cancel=cancel)
            n = part.shape[-1]
            out[..., offset : offset + n] += weight[:n] * part
            total[offset : offset + n] += weight[:n]
        return out / total
    valid = model.valid_length(length)
    x = mix.padded(valid).to(device)
    with torch.no_grad():
        out = model(x)
    return center_trim(out, length)


def apply_model(models: list, weights: list[list[float]] | None, mix: torch.Tensor, *, shifts: int = 1, split: bool = True,
                overlap: float = 0.25, transition_power: float = 1.0, seed: int = 0, device, cancel: Callable[[], None]) -> torch.Tensor:
    """mix [batch, channels, samples] -> [batch, sources, channels, samples]. A bag (several models and their per-source weights)
    sums each model's sources times its weights and divides by the summed weights."""
    gen = torch.Generator().manual_seed(int(seed))
    sources = len(models[0].sources)
    if weights is None:
        weights = [[1.0] * sources for _ in models]
    out = 0.0
    totals = torch.zeros(sources, device=device)
    for model, w in zip(models, weights):
        res = _apply_single(model, TensorChunk(mix), shifts=shifts, split=split, overlap=overlap, transition_power=transition_power,
                            segment=float(model.segment), gen=gen, device=device, cancel=cancel)
        wt = torch.tensor(w, device=device)
        out = out + res * wt[None, :, None, None]
        totals += wt
    return out / totals[None, :, None, None]
