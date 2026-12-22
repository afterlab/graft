"""Overtone's signal side: the invertible Mid/Side cubic-compressed STFT, the two-step flow sampler and the overlap-add over long audio.

The sound is 48 kHz stereo; Mid = (L + R) / sqrt 2 and Side = (L - R) / sqrt 2 are transformed with a 2048-point Hann STFT (hop 512),
the 1025th bin (Nyquist) is dropped, and each complex bin Z becomes Z |Z|^(-2/3), a magnitude of |Z|^(1/3). The network sees the four
planes (Mid real and imaginary, Side real and imaginary) of 1024 bins. The flow starts from the damaged sound's own spectrogram plus noise
that is strongest at low frequencies, and goes to the restored one in `steps` Euler steps; the last step takes the network's estimate.

Adapted from fakerybakery/overtone (Apache-2.0), overtone/spectral.py, overtone/models.py (OvertoneFlowModel) and overtone/inference.py
(Overtone.enhance); see SOURCE.md.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator

import numpy as np
import torch

SAMPLE_RATE = 48000
N_FFT = 2048
HOP = 512
N_FREQ = 1024  # the Nyquist bin is dropped so that the convolutions halve cleanly
SQRT2_INV = 1.0 / math.sqrt(2.0)
CHUNK_SECONDS = 2.72  # the release's window of audio, overlapped by a quarter
OVERLAP = 0.25
MIN_SAMPLES = 2 * N_FFT  # shorter audio is padded with silence for the transform and cut back after

Noise = Callable[[int, tuple[int, ...]], torch.Tensor]


def rms_normalize(wav: torch.Tensor, target: float = 0.1, eps: float = 1e-4) -> tuple[torch.Tensor, torch.Tensor]:
    """The stereo waveform scaled to a root mean square of `target`; divide by the returned gain to undo it."""
    rms = torch.sqrt(torch.mean(wav.float() ** 2, dim=(-2, -1), keepdim=True)).clamp(min=eps)
    gain = target / rms
    return wav * gain, gain


def sigma_envelope(device: torch.device | str = "cpu", low: float = 0.28, high: float = 0.08) -> torch.Tensor:
    """The prior's noise level per frequency bin, `[1, 1, 1024, 1]`: 0.28 at 0 Hz falling to 0.08 at 24 kHz."""
    freqs = torch.linspace(0.0, SAMPLE_RATE / 2.0, N_FREQ)
    frac = (freqs / (SAMPLE_RATE / 2.0)).clamp(0.0, 1.0)
    return (high + (low - high) * (1.0 - frac).pow(1.5)).view(1, 1, N_FREQ, 1).to(device)


def encode(wav: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """`[B, 2, N]` waveform -> `[B, 4, 1024, T]` float32 (Mid real, Mid imaginary, Side real, Side imaginary)."""
    wav = wav.float()
    b, c, n = wav.shape
    if c != 2:
        raise ValueError(f"expected a stereo waveform [B, 2, N], got {tuple(wav.shape)}")
    ms = torch.stack([(wav[:, 0] + wav[:, 1]) * SQRT2_INV, (wav[:, 0] - wav[:, 1]) * SQRT2_INV], dim=1).reshape(b * 2, n)
    stft = torch.stft(ms, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT, window=torch.hann_window(N_FFT, device=wav.device), center=True,
                      pad_mode="reflect", return_complex=True)
    stft = stft[:, :N_FREQ].view(b, 2, N_FREQ, -1)
    z = stft * (stft.abs() + eps).pow(-2.0 / 3.0)
    return torch.stack([z[:, 0].real, z[:, 0].imag, z[:, 1].real, z[:, 1].imag], dim=1)


def decode(spec: torch.Tensor, length: int | None = None) -> torch.Tensor:
    """`[B, 4, 1024, T]` -> `[B, 2, N]` float32 waveform (the compression undone, planes clamped to +-12 first)."""
    spec = spec.float().clamp(-12.0, 12.0)
    b, c, f, t = spec.shape
    if c != 4 or f != N_FREQ:
        raise ValueError(f"expected [B, 4, {N_FREQ}, T], got {tuple(spec.shape)}")
    z = torch.stack([torch.complex(spec[:, 0], spec[:, 1]), torch.complex(spec[:, 2], spec[:, 3])], dim=1)
    stft = z * (z.real.pow(2) + z.imag.pow(2))
    full = torch.cat([stft, torch.zeros(b, 2, 1, t, device=spec.device, dtype=stft.dtype)], dim=2).reshape(b * 2, N_FREQ + 1, t)
    ms = torch.istft(full, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT, window=torch.hann_window(N_FFT, device=spec.device), center=True,
                     length=length).view(b, 2, -1)
    return torch.stack([(ms[:, 0] + ms[:, 1]) * SQRT2_INV, (ms[:, 0] - ms[:, 1]) * SQRT2_INV], dim=1)


def cpu_noise(seed: int, shape: tuple[int, ...]) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(int(seed)), dtype=torch.float32)


@torch.inference_mode()
def enhance_spec(net: torch.nn.Module, y: torch.Tensor, steps: int, seed: int, noise: Noise = cpu_noise) -> torch.Tensor:
    """The restored spectrogram from the damaged one `y` ([B, 4, 1024, T]): the prior, then `steps` Euler steps of the flow."""
    dtype = next(net.parameters()).dtype
    y = y.float()
    x = y + sigma_envelope(y.device) * noise(seed, tuple(y.shape)).to(y.device)
    ts = torch.linspace(0.0, 1.0, steps + 1, device=y.device, dtype=torch.float32)
    for i in range(steps):
        t0 = ts[i]
        x1 = net(x.to(dtype), y.to(dtype), t0.expand(y.shape[0])).float()
        if i == steps - 1:
            return x1
        x = x + (ts[i + 1] - t0) * (x1 - x) / (1.0 - t0).clamp(min=1e-4)
    return x


@torch.inference_mode()
def enhance_wav(net: torch.nn.Module, wav: torch.Tensor, steps: int, seed: int, noise: Noise = cpu_noise) -> torch.Tensor:
    """`[B, 2, N]` -> `[B, 2, N]`: normalise the level, transform, restore, transform back, restore the level."""
    wav = wav.float()
    quiet, gain = rms_normalize(wav)
    return decode(enhance_spec(net, encode(quiet), steps, seed, noise), length=wav.shape[-1]) / gain


def windows(n: int, chunk_seconds: float = CHUNK_SECONDS, overlap: float = OVERLAP) -> tuple[int, int, list[tuple[int, int]]]:
    """(chunk length, hop, [(start, end)]) of the overlapping chunks of `n` samples; one chunk when the audio fits."""
    frames = max(64, int(round(chunk_seconds * SAMPLE_RATE / HOP)))
    length = (frames - 1) * HOP
    hop = max(HOP * 8, int(length * (1.0 - overlap)))
    spans, pos = [], 0
    while True:
        end = min(n, pos + length)
        spans.append((pos, end))
        if end == n or n <= length:
            break
        pos += hop
    return length, hop, spans


def enhance(net: torch.nn.Module, wav: torch.Tensor, steps: int = 2, seed: int = 42, noise: Noise = cpu_noise,
            on_chunk: Callable[[int, int], None] | None = None) -> torch.Tensor:
    """Restore `[2, N]` 48 kHz stereo audio of any length. Audio longer than one chunk (2.72 s) goes through in overlapping chunks, each with its
    own seed (seed + its number), faded into each other with a raised cosine over the overlap; the first and last chunk keep their outer edge."""
    device = next(net.parameters()).device
    n = wav.shape[-1]
    if n < MIN_SAMPLES:
        return enhance(net, torch.nn.functional.pad(wav, (0, MIN_SAMPLES - n)), steps, seed, noise, on_chunk)[:, :n]
    length, hop, spans = windows(n)

    def run(segment: torch.Tensor, index: int) -> torch.Tensor:
        if on_chunk:
            on_chunk(index, len(spans))
        return enhance_wav(net, segment.to(device)[None], steps, seed + index, noise)[0].cpu()

    if len(spans) == 1:
        return run(wav, 0)
    fade = length - hop
    win = np.ones(length, dtype=np.float64)
    if fade > 0:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade)))
        win[:fade], win[-fade:] = ramp, ramp[::-1]
    out = np.zeros((2, n), dtype=np.float64)
    weight = np.zeros((1, n), dtype=np.float64)
    source = wav.float().cpu().numpy()
    for index, (pos, end) in enumerate(spans):
        segment = source[:, pos:end]
        size = segment.shape[1]
        if size < length:
            segment = np.pad(segment, ((0, 0), (0, length - size)), mode="reflect")
        part = run(torch.from_numpy(np.ascontiguousarray(segment)), index).numpy()[:, :size]
        w = win[:size].copy()
        if pos == 0:
            w[:fade] = 1.0
        if end == n:
            w[-min(fade, size):] = 1.0
        out[:, pos:end] += part * w[None]
        weight[:, pos:end] += w[None]
    return torch.from_numpy((out / np.maximum(weight, 1e-8)).astype(np.float32))
