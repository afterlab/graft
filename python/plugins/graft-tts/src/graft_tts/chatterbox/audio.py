"""Audio helpers for the Chatterbox port, all torch / numpy: the librosa, torchaudio, scipy and pyloudnorm calls of the
upstream code are replaced here by Graft's shared dsp module (resampling, mel filters) and the few routines below."""

from __future__ import annotations

import math

import numpy as np
import torch

try:  # the plugin worker puts graft_core on the path
    from graft_core.toolkit import audio as dsp
except ImportError:  # pragma: no cover - standalone checks without the core package
    dsp = None


def resample(x: torch.Tensor, orig: int, new: int) -> torch.Tensor:
    """Band-limited resampling of [..., S] (the shared windowed-sinc resampler)."""
    if orig == new:
        return x
    return dsp.resample_sinc(x, orig, new)


def mel_filters(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> torch.Tensor:
    """librosa.filters.mel (Slaney scale and norm), [n_mels, n_fft // 2 + 1]."""
    return dsp.mel_filters(sr, n_fft, n_mels, fmin, fmax)


# ---- Kaldi filterbank (torchaudio.compliance.kaldi.fbank with the defaults the speaker encoder uses) ----

_EPS = torch.finfo(torch.float32).eps


def _kaldi_mel_banks(num_bins: int, padded: int, sample_freq: float, low_freq: float, high_freq: float) -> torch.Tensor:
    num_fft_bins = padded // 2
    nyquist = 0.5 * sample_freq
    if high_freq <= 0.0:
        high_freq += nyquist
    fft_bin_width = sample_freq / padded

    def mel(f):
        return 1127.0 * torch.log(1.0 + f / 700.0)

    mel_low, mel_high = mel(torch.tensor(float(low_freq))), mel(torch.tensor(float(high_freq)))
    delta = (mel_high - mel_low) / (num_bins + 1)
    b = torch.arange(num_bins).unsqueeze(1)
    left, center, right = mel_low + b * delta, mel_low + (b + 1.0) * delta, mel_low + (b + 2.0) * delta
    m = mel(fft_bin_width * torch.arange(num_fft_bins).unsqueeze(0))
    up, down = (m - left) / (center - left), (right - m) / (right - center)
    return torch.clamp(torch.minimum(up, down), min=0.0)  # [num_bins, num_fft_bins]


def kaldi_fbank(wave: torch.Tensor, num_mel_bins: int = 80, sample_frequency: float = 16000.0, frame_length_ms: float = 25.0,
                frame_shift_ms: float = 10.0, preemphasis: float = 0.97, low_freq: float = 20.0, high_freq: float = 0.0) -> torch.Tensor:
    """Log mel filterbank [frames, bins] of one mono waveform [S]: povey window, DC removal, pre-emphasis, power spectrum,
    snipped edges, no dither."""
    wave = wave.float().reshape(-1)
    size = int(sample_frequency * frame_length_ms * 0.001)
    shift = int(sample_frequency * frame_shift_ms * 0.001)
    padded = 1 << (size - 1).bit_length()
    if wave.numel() < size:
        return torch.empty(0, num_mel_bins, device=wave.device)
    frames = wave.unfold(0, size, shift)  # [m, size]
    frames = frames - frames.mean(dim=1, keepdim=True)
    shifted = torch.nn.functional.pad(frames.unsqueeze(0), (1, 0), mode="replicate").squeeze(0)
    frames = frames - preemphasis * shifted[:, :-1]
    frames = frames * torch.hann_window(size, periodic=False, device=wave.device).pow(0.85).unsqueeze(0)
    frames = torch.nn.functional.pad(frames, (0, padded - size))
    spectrum = torch.fft.rfft(frames).abs().pow(2.0)
    banks = torch.nn.functional.pad(_kaldi_mel_banks(num_mel_bins, padded, sample_frequency, low_freq, high_freq), (0, 1)).to(wave.device)
    return torch.clamp(spectrum @ banks.T, min=_EPS).log()


# ---- librosa.effects.trim ----


def trim_silence(wav: np.ndarray, top_db: float = 20.0, frame_length: int = 2048, hop: int = 512) -> np.ndarray:
    """Drop leading and trailing frames quieter than top_db below the loudest frame (librosa.effects.trim)."""
    y = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
    padded = torch.nn.functional.pad(y, (frame_length // 2, frame_length // 2))
    if padded.numel() < frame_length:
        return wav
    rms = padded.unfold(0, frame_length, hop).pow(2).mean(dim=1).sqrt()
    db = 20.0 * torch.log10(torch.clamp(rms, min=1e-5)) - 20.0 * math.log10(max(1e-5, float(rms.max())))
    idx = torch.nonzero(db > -top_db).flatten()
    if idx.numel() == 0:
        return wav[:0]
    return wav[int(idx[0]) * hop: min(len(wav), (int(idx[-1]) + 1) * hop)]


# ---- ITU-R BS.1770 integrated loudness (mono), what pyloudnorm.Meter computes ----


def _biquad(x: np.ndarray, b, a) -> np.ndarray:
    b0, b1, b2 = (v / a[0] for v in b)
    a1, a2 = a[1] / a[0], a[2] / a[0]
    y = np.empty_like(x)
    x1 = x2 = y1 = y2 = 0.0
    for i, v in enumerate(x.tolist()):
        o = b0 * v + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        y[i] = o
        x2, x1, y2, y1 = x1, v, y1, o
    return y


def integrated_loudness(wav: np.ndarray, sr: int, block: float = 0.4) -> float:
    """LUFS of a mono waveform with the K-weighting filters and the two-stage gate. Raises ValueError when shorter than a block."""
    x = np.asarray(wav, dtype=np.float64)
    if len(x) < block * sr:
        raise ValueError("audio shorter than the 400 ms gating block")
    # high shelf (f0 1681.97 Hz, +4 dB), then high pass (38.135 Hz, Q 0.5003)
    A, w0, Q = 10 ** (3.999843853973347 / 40), 2 * math.pi * 1681.9744509555319 / sr, 0.7071752369554193
    al, c = math.sin(w0) / (2 * Q), math.cos(w0)
    sa = math.sqrt(A)
    x = _biquad(x, [A * ((A + 1) + (A - 1) * c + 2 * sa * al), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - 2 * sa * al)],
                [(A + 1) - (A - 1) * c + 2 * sa * al, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - 2 * sa * al])
    w0, Q = 2 * math.pi * 38.13547087602444 / sr, 0.5003270373238773
    al, c = math.sin(w0) / (2 * Q), math.cos(w0)
    x = _biquad(x, [(1 + c) / 2, -(1 + c), (1 + c) / 2], [1 + al, -2 * c, 1 - al])
    step, size = int(0.1 * sr), int(block * sr)
    n = int(round((len(x) - size) / step)) + 1
    z = np.array([np.mean(x[i * step: i * step + size] ** 2) for i in range(n)])
    l = -0.691 + 10 * np.log10(np.maximum(z, 1e-30))
    keep = l >= -70.0
    if not keep.any():
        return float("-inf")
    rel = -0.691 + 10 * np.log10(max(z[keep].mean(), 1e-30)) - 10.0
    keep = (l > rel) & (l > -70.0)
    if not keep.any():
        return float("-inf")
    return float(-0.691 + 10 * np.log10(max(z[keep].mean(), 1e-30)))
