"""Signal processing for audio packages, all torch (no librosa, torchaudio, soundfile or sox in the shared env):
STFT and inverse STFT, librosa-compatible mel filters (Slaney and HTK scales, Slaney norm) and mel spectrograms,
and a windowed-sinc resampler. Waveforms are [..., S] float tensors; spectrograms follow librosa's [..., F, T]."""

from __future__ import annotations

import math
from typing import Any

import torch


def window(kind: str, length: int, *, device: Any = None, dtype: Any = None) -> torch.Tensor:
    """A periodic window (the STFT convention: librosa and scipy with fftbins=True)."""
    kw = {"periodic": True, "device": device, "dtype": dtype or torch.float32}
    if kind == "hann":
        return torch.hann_window(length, **kw)
    if kind == "hamming":
        return torch.hamming_window(length, **kw)
    if kind == "blackman":
        return torch.blackman_window(length, **kw)
    if kind in ("rect", "boxcar", "ones"):
        return torch.ones(length, device=device, dtype=kw["dtype"])
    raise ValueError(f"unknown window {kind!r}; use hann, hamming, blackman or rect")


def stft(x: torch.Tensor, n_fft: int = 2048, hop: int | None = None, win_length: int | None = None, win: str | torch.Tensor = "hann",
         center: bool = True, pad_mode: str = "reflect") -> torch.Tensor:
    """Complex STFT [..., n_fft // 2 + 1, T] of [..., S], librosa's defaults (centred frames, reflect padding)."""
    hop = hop or n_fft // 4
    win_length = win_length or n_fft
    w = win if isinstance(win, torch.Tensor) else window(win, win_length, device=x.device, dtype=x.dtype if x.is_floating_point() else None)
    return torch.stft(x, n_fft, hop_length=hop, win_length=win_length, window=w.to(x.device), center=center, pad_mode=pad_mode,
                      return_complex=True)


def istft(spec: torch.Tensor, n_fft: int = 2048, hop: int | None = None, win_length: int | None = None, win: str | torch.Tensor = "hann",
          center: bool = True, length: int | None = None) -> torch.Tensor:
    """Inverse of `stft` (overlap-add with window-square normalisation), optionally trimmed or padded to `length`."""
    hop = hop or n_fft // 4
    win_length = win_length or n_fft
    w = win if isinstance(win, torch.Tensor) else window(win, win_length, device=spec.device)
    return torch.istft(spec, n_fft, hop_length=hop, win_length=win_length, window=w.to(spec.device), center=center, length=length)


# ---- mel scale and filters (librosa.filters.mel, htk=False and norm="slaney" by default) ----

_F_SP = 200.0 / 3
_MIN_LOG_HZ = 1000.0
_MIN_LOG_MEL = _MIN_LOG_HZ / _F_SP
_LOG_STEP = math.log(6.4) / 27.0


def hz_to_mel(f: torch.Tensor | float, htk: bool = False) -> torch.Tensor:
    f = torch.as_tensor(f, dtype=torch.float64)
    if htk:
        return 2595.0 * torch.log10(1.0 + f / 700.0)
    mel = f / _F_SP
    return torch.where(f >= _MIN_LOG_HZ, _MIN_LOG_MEL + torch.log(torch.clamp(f, min=1e-30) / _MIN_LOG_HZ) / _LOG_STEP, mel)


def mel_to_hz(m: torch.Tensor | float, htk: bool = False) -> torch.Tensor:
    m = torch.as_tensor(m, dtype=torch.float64)
    if htk:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    hz = m * _F_SP
    return torch.where(m >= _MIN_LOG_MEL, _MIN_LOG_HZ * torch.exp(_LOG_STEP * (m - _MIN_LOG_MEL)), hz)


def mel_frequencies(n_mels: int, fmin: float, fmax: float, htk: bool = False) -> torch.Tensor:
    """n_mels centre frequencies in Hz, evenly spaced on the mel scale between fmin and fmax (float64)."""
    lo, hi = hz_to_mel(fmin, htk), hz_to_mel(fmax, htk)
    return mel_to_hz(torch.linspace(float(lo), float(hi), n_mels, dtype=torch.float64), htk)


def mel_filters(sr: int, n_fft: int, n_mels: int = 128, fmin: float = 0.0, fmax: float | None = None, htk: bool = False,
                norm: str | None = "slaney", dtype: Any = torch.float32) -> torch.Tensor:
    """Triangular mel filter bank [n_mels, n_fft // 2 + 1], the same numbers as librosa.filters.mel."""
    fmax = float(sr) / 2 if fmax is None else fmax
    fft_freqs = torch.linspace(0.0, float(sr) / 2, 1 + n_fft // 2, dtype=torch.float64)
    mel_f = mel_frequencies(n_mels + 2, fmin, fmax, htk)
    fdiff = mel_f[1:] - mel_f[:-1]
    ramps = mel_f[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = torch.clamp(torch.minimum(lower, upper), min=0.0)
    if norm == "slaney":
        weights = weights * (2.0 / (mel_f[2: n_mels + 2] - mel_f[:n_mels]))[:, None]
    elif norm is not None:
        raise ValueError("norm must be 'slaney' or None")
    return weights.to(dtype)


def mel_spectrogram(x: torch.Tensor, sr: int, n_fft: int = 2048, hop: int | None = None, n_mels: int = 128, fmin: float = 0.0,
                    fmax: float | None = None, power: float = 2.0, htk: bool = False, norm: str | None = "slaney",
                    win_length: int | None = None, center: bool = True) -> torch.Tensor:
    """[..., n_mels, T] mel spectrogram of [..., S] (librosa.feature.melspectrogram)."""
    mag = stft(x, n_fft, hop, win_length, center=center).abs() ** power
    fb = mel_filters(sr, n_fft, n_mels, fmin, fmax, htk, norm, dtype=mag.dtype).to(mag.device)
    return torch.matmul(fb, mag)


def power_to_db(s: torch.Tensor, ref: float = 1.0, amin: float = 1e-10, top_db: float | None = 80.0) -> torch.Tensor:
    """A power spectrogram in decibels relative to `ref`, at most `top_db` below its peak (librosa's `power_to_db`)."""
    db = 10.0 * torch.log10(torch.clamp(s, min=amin)) - 10.0 * math.log10(max(amin, abs(ref)))
    if top_db is not None:
        db = torch.maximum(db, db.max() - top_db)
    return db


# ---- resampling ----


def resample(x: torch.Tensor, orig_rate: int, new_rate: int, lowpass_filter_width: int = 6, rolloff: float = 0.99) -> torch.Tensor:
    """Band-limited resampling of [..., S] by a Hann-windowed sinc kernel (the polyphase form with the rates divided by
    their gcd). Returns [..., ceil(S * new_rate / orig_rate)]; equal rates return the input."""
    orig_rate, new_rate = int(orig_rate), int(new_rate)
    if orig_rate <= 0 or new_rate <= 0:
        raise ValueError("sample rates must be positive")
    if orig_rate == new_rate:
        return x
    gcd = math.gcd(orig_rate, new_rate)
    orig, new = orig_rate // gcd, new_rate // gcd
    base = min(orig, new) * rolloff
    width = math.ceil(lowpass_filter_width * orig / base)
    idx = torch.arange(-width, width + orig, dtype=torch.float64)[None, None] / orig  # [1, 1, K]
    t = torch.arange(0, -new, -1, dtype=torch.float64)[:, None, None] / new + idx  # [new, 1, K]
    t = (t * base).clamp(-lowpass_filter_width, lowpass_filter_width)
    win = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t = t * math.pi
    kernels = torch.where(t == 0, torch.ones_like(t), torch.sin(t) / torch.where(t == 0, torch.ones_like(t), t)) * win * (base / orig)
    kernels = kernels.to(device=x.device, dtype=x.dtype if x.is_floating_point() else torch.float32)
    shape, length = x.shape[:-1], x.shape[-1]
    flat = x.reshape(-1, 1, length).to(kernels.dtype)
    flat = torch.nn.functional.pad(flat, (width, width + orig))
    out = torch.nn.functional.conv1d(flat, kernels, stride=orig)  # [N, new, L']
    out = out.transpose(1, 2).reshape(out.shape[0], -1)[:, : math.ceil(new * length / orig)]
    return out.reshape(*shape, -1)
