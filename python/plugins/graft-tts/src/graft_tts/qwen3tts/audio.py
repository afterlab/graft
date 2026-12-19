"""Audio helpers for the Qwen3-TTS port: Graft's shared dsp module (resampling, mel filters)."""

from __future__ import annotations

import torch

try:  # the plugin worker puts graft_core on the path
    from graft_core.toolkit import audio as dsp
except ImportError:  # pragma: no cover - standalone checks without the core package
    dsp = None


def resample(x: torch.Tensor, orig: int, new: int) -> torch.Tensor:
    """Band-limited resampling of [..., S]."""
    return x if orig == new else dsp.resample_sinc(x, orig, new)


def mel_filters(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> torch.Tensor:
    """librosa.filters.mel (Slaney scale and norm), [n_mels, n_fft // 2 + 1]."""
    return dsp.mel_filters(sr, n_fft, n_mels, fmin, fmax)
