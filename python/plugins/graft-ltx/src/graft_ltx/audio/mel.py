"""The mel front end of the audio VAE: causal STFT (n_fft 1024, hop 160, periodic Hann) at 16 kHz, 64 Slaney mel bins up to
8 kHz, magnitude spectrogram, natural log of the clamped mel energies."""

from __future__ import annotations

import math
from functools import lru_cache

import torch
import torch.nn.functional as F

N_FFT, HOP, MELS, RATE, FMAX = 1024, 160, 64, 16000, 8000.0


def _hz_to_mel(f: torch.Tensor) -> torch.Tensor:
    lo, step, logstep = 1000.0, 200.0 / 3, math.log(6.4) / 27.0
    return torch.where(f >= lo, lo / step + torch.log(f.clamp_min(1e-9) / lo) / logstep, f / step)


def _mel_to_hz(m: torch.Tensor) -> torch.Tensor:
    lo, step, logstep = 1000.0, 200.0 / 3, math.log(6.4) / 27.0
    return torch.where(m >= lo / step, lo * torch.exp(logstep * (m - lo / step)), m * step)


@lru_cache(maxsize=2)
def _bases(n_fft: int = N_FFT, mels: int = MELS, rate: int = RATE, fmax: float = FMAX) -> tuple[torch.Tensor, torch.Tensor]:
    """(STFT basis `[n_fft + 2, 1, n_fft]` real then imaginary parts times the window, mel filterbank `[mels, n_fft / 2 + 1]`)."""
    n = torch.arange(n_fft, dtype=torch.float64)
    window = 0.5 - 0.5 * torch.cos(2 * math.pi * n / n_fft)  # periodic Hann
    k = torch.arange(n_fft // 2 + 1, dtype=torch.float64)[:, None] * n[None, :]
    basis = torch.cat([torch.cos(2 * math.pi * k / n_fft) * window, -torch.sin(2 * math.pi * k / n_fft) * window], dim=0)
    freqs = torch.linspace(0, rate // 2, n_fft // 2 + 1, dtype=torch.float64)
    pts = _mel_to_hz(torch.linspace(float(_hz_to_mel(torch.tensor(0.0, dtype=torch.float64))),
                                    float(_hz_to_mel(torch.tensor(fmax, dtype=torch.float64))), mels + 2, dtype=torch.float64))
    diff = pts[1:] - pts[:-1]
    slopes = pts[None, :] - freqs[:, None]
    fb = torch.clamp(torch.minimum(-slopes[:, :-2] / diff[:-1], slopes[:, 2:] / diff[1:]), min=0.0)
    fb = fb * (2.0 / (pts[2: mels + 2] - pts[:mels]))[None, :]  # Slaney normalisation
    return basis.float().unsqueeze(1), fb.T.float().contiguous()


def log_mel(wave: torch.Tensor) -> torch.Tensor:
    """Waveform `[B, C, S]` at 16 kHz -> log-mel `[B, C, S // 160, 64]`."""
    b, c, s = wave.shape
    basis, mel = _bases()
    basis, mel = basis.to(wave.device, torch.float32), mel.to(wave.device, torch.float32)
    x = F.pad(wave.reshape(b * c, 1, s).float(), (N_FFT - HOP, 0))
    spec = F.conv1d(x, basis, stride=HOP)
    n = spec.shape[1] // 2
    mag = torch.sqrt(spec[:, :n] ** 2 + spec[:, n:] ** 2)
    out = torch.log(torch.clamp(torch.matmul(mel, mag), min=1e-5))
    return out.transpose(1, 2).reshape(b, c, -1, MELS)
