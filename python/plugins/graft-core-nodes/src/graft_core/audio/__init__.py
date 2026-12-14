"""Audio helpers shared by every audio package: layout conventions here, signal processing in `dsp` (all torch)."""

from __future__ import annotations

from typing import Any


def as_bcs(x: Any) -> Any:
    """A waveform as [B, C, S]: [S] becomes [1, 1, S] and [C, S] becomes [1, C, S]."""
    if x.ndim == 1:
        return x.reshape(1, 1, -1)
    if x.ndim == 2:
        return x.unsqueeze(0)
    if x.ndim == 3:
        return x
    raise ValueError(f"audio is [S], [C, S] or [B, C, S], got {tuple(x.shape)}")


def duration_s(waveform: Any, sample_rate: int) -> float:
    return float(waveform.shape[-1]) / float(sample_rate)
