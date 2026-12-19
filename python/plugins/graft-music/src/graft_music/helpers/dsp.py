"""Tempo, beats and time stretching, all torch and written for this pack (no librosa or rubberband).

- `onset_envelope`: log-mel spectral flux at 100 frames per second (mono mix, 22.05 kHz analysis).
- `tempo`: autocorrelation of the envelope over 30..300 BPM weighted by a log-normal prior around 120 BPM (the
  classic tempogram estimate), refined to a fraction of a lag.
- `beats`: dynamic-programming beat tracking (Ellis 2007): beats on strong onsets spaced close to the tempo.
- `time_stretch`: WSOLA (waveform-similarity overlap-add): 50 ms Hann frames, each output frame taken from near its
  nominal input position at the offset that best continues the previous frame, so pitch is kept.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from graft_core.toolkit import audio as dsp

RATE = 22050
HOP = RATE // 100  # 100 envelope frames per second (220.5 -> 220)
FPS = RATE / HOP


def _mono(x: torch.Tensor, rate: int) -> torch.Tensor:
    m = x.float().mean(dim=0) if x.ndim == 2 else x.float()
    return dsp.resample_sinc(m, rate, RATE) if rate != RATE else m


def onset_envelope(x: torch.Tensor, rate: int) -> torch.Tensor:
    """Onset strength `[T]` at FPS frames per second (positive log-mel flux, mean over bands, high-passed)."""
    m = _mono(x, rate)
    if m.numel() < 2048:
        m = F.pad(m, (0, 2048 - m.numel()))
    mel = dsp.mel_spectrogram(m, RATE, n_fft=2048, hop=HOP, n_mels=64)
    db = dsp.power_to_db(mel, top_db=80.0)
    flux = (db[:, 1:] - db[:, :-1]).clamp(min=0).mean(dim=0)
    flux = F.pad(flux, (1, 0))
    smooth = F.avg_pool1d(flux[None, None], 31, stride=1, padding=15, count_include_pad=False)[0, 0]
    return (flux - smooth).clamp(min=0)


def tempo(env: torch.Tensor, lo: float = 30.0, hi: float = 300.0, prior: float = 120.0) -> tuple[float, float]:
    """(BPM, confidence 0..1) from the envelope's autocorrelation."""
    e = env - env.mean()
    n = e.numel()
    if n < 8 or float(e.abs().sum()) == 0.0:
        return 0.0, 0.0
    spec = torch.fft.rfft(e, n=2 * n)
    ac = torch.fft.irfft(spec * spec.conj(), n=2 * n)[:n]
    ac = ac / ac[0].clamp(min=1e-9)
    lags = torch.arange(n, dtype=torch.float32)
    lag_lo, lag_hi = int(math.floor(60.0 * FPS / hi)), min(n - 2, int(math.ceil(60.0 * FPS / lo)))
    if lag_hi <= lag_lo + 1:
        return 0.0, 0.0
    bpm = 60.0 * FPS / lags[lag_lo:lag_hi].clamp(min=1)
    weight = torch.exp(-0.5 * (torch.log2(bpm / prior) / 1.0) ** 2)
    score = ac[lag_lo:lag_hi] * weight
    i = int(torch.argmax(score))
    k = lag_lo + i
    a, b, c = float(ac[k - 1]), float(ac[k]), float(ac[k + 1])
    den = a - 2 * b + c
    frac = 0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0
    lag = k + max(-0.5, min(0.5, frac))
    return 60.0 * FPS / lag, float(max(0.0, min(1.0, b)))


def beats(env: torch.Tensor, bpm: float, tightness: float = 100.0) -> list[float]:
    """Beat times in seconds (dynamic programming over the envelope)."""
    if bpm <= 0 or env.numel() < 4:
        return []
    period = 60.0 * FPS / bpm
    e = (env / env.std().clamp(min=1e-9)).tolist()
    n = len(e)
    score, back = [0.0] * n, [-1] * n
    lo, hi = int(round(period / 2)), int(round(period * 2))
    for t in range(n):
        best, arg = 0.0, -1
        for p in range(max(0, t - hi), max(0, t - lo + 1)):
            gap = (t - p) / period
            s = score[p] - tightness * (math.log(gap) ** 2)
            if arg < 0 or s > best:
                best, arg = s, p
        score[t] = e[t] + (best if arg >= 0 else 0.0)
        back[t] = arg
    tail = max(range(max(0, n - hi), n), key=lambda t: score[t])
    path = []
    t = tail
    while t >= 0:
        path.append(t)
        t = back[t]
    path.reverse()
    return [p / FPS for p in path]


def time_stretch(x: torch.Tensor, rate: int, factor: float) -> torch.Tensor:
    """`[C, S]` played `factor` times as fast (2 = half the length), pitch kept (WSOLA)."""
    if factor <= 0:
        raise ValueError("the speed factor must be above 0")
    if abs(factor - 1.0) < 1e-9:
        return x.clone()
    x = x.float()
    frame = max(64, int(0.05 * rate)) // 2 * 2
    hop_out = frame // 2
    hop_in = hop_out * factor
    tol = frame // 4
    win = torch.hann_window(frame, periodic=True)
    n_out = int(math.ceil(x.shape[-1] / factor))
    frames = int(math.ceil(n_out / hop_out)) + 1
    pad = F.pad(x, (tol + frame, tol + 2 * frame + int(hop_in) + 1))
    out = torch.zeros(x.shape[0], frames * hop_out + frame)
    norm = torch.zeros(frames * hop_out + frame)
    mono = pad.mean(dim=0)
    prev_end = None
    for i in range(frames):
        nominal = int(round(i * hop_in)) + tol + frame
        if prev_end is None:
            pos = nominal
        else:
            target = mono[prev_end: prev_end + frame]
            seg = mono[nominal - tol: nominal + tol + frame]
            if seg.numel() < frame + 1 or target.numel() < frame:
                pos = nominal
            else:
                corr = F.conv1d(seg[None, None], target[None, None])[0, 0]  # cross-correlation
                pos = nominal - tol + int(torch.argmax(corr))
        piece = pad[:, pos: pos + frame]
        if piece.shape[-1] < frame:
            piece = F.pad(piece, (0, frame - piece.shape[-1]))
        o = i * hop_out
        out[:, o: o + frame] += piece * win
        norm[o: o + frame] += win
        prev_end = pos + hop_out
    return (out / norm.clamp(min=1e-3))[:, :n_out]
