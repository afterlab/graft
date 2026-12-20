"""Audio DSP on float32 tensors shaped [channels, samples]: resample, channel layout, trim/pad/fit, crossfade/concat,
mix, gain/fade and loudness (ITU-R BS.1770-4 K-weighting with gating, true peak). Pure functions; no I/O, no graph types."""

from __future__ import annotations

import math

import graft as g
import numpy as np
import torch
from scipy import signal

LOUDNESS_FLOOR = -70.0  # the BS.1770 absolute gate, also what silence reports
BLOCK_S = 0.4


class AudioError(g.UserError, ValueError):
    """A request the audio cannot satisfy."""


def n_samples(seconds: float, rate: int) -> int:
    return max(int(round(float(seconds) * rate)), 0)


def check(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 2:
        raise AudioError(f"audio must be [channels, samples], got {tuple(x.shape)}")
    return x


# ---- rate and channels ----


def resample(x: torch.Tensor, rate: int, new_rate: int) -> torch.Tensor:
    """Polyphase Kaiser-window resampling; length is ceil(n * new_rate / rate)."""
    check(x)
    if rate <= 0 or new_rate <= 0:
        raise AudioError("sample rates must be positive")
    if rate == new_rate or x.shape[1] == 0:
        return x
    g = math.gcd(rate, new_rate)
    y = signal.resample_poly(x.double().numpy(), new_rate // g, rate // g, axis=1, window=("kaiser", 12.0))
    return torch.from_numpy(np.ascontiguousarray(y)).to(x.dtype)


def to_mono(x: torch.Tensor) -> torch.Tensor:
    """`[1, samples]`: the mean of the channels."""
    return check(x).mean(dim=0, keepdim=True)


def to_stereo(x: torch.Tensor) -> torch.Tensor:
    """`[2, samples]`: mono on both sides, or the first two channels."""
    check(x)
    if x.shape[0] == 1:
        return x.repeat(2, 1)
    return x[:2].clone()  # more than two channels: the first two (front left and right)


def split_channels(x: torch.Tensor) -> list[torch.Tensor]:
    return [c.unsqueeze(0) for c in check(x)]


def join_channels(parts: list[torch.Tensor]) -> torch.Tensor:
    """Parts are stacked as channels; a shorter one is padded with silence to the longest."""
    n = max(p.shape[1] for p in parts)
    return torch.cat([pad_to(to_mono(p), n) for p in parts], dim=0)


def match_channels(parts: list[torch.Tensor]) -> list[torch.Tensor]:
    """Bring every part to the widest channel count (mono is copied up; a mismatch beyond that is an error)."""
    width = max(p.shape[0] for p in parts)
    out = []
    for p in parts:
        if p.shape[0] == width:
            out.append(p)
        elif p.shape[0] == 1:
            out.append(p.repeat(width, 1))
        else:
            raise AudioError(f"cannot combine {p.shape[0]}-channel and {width}-channel audio; use Audio to mono or Audio to stereo first")
    return out


# ---- length ----


def pad_to(x: torch.Tensor, n: int) -> torch.Tensor:
    return x if x.shape[1] >= n else torch.nn.functional.pad(x, (0, n - x.shape[1]))


def trim(x: torch.Tensor, rate: int, start: float, end: float = 0.0) -> torch.Tensor:
    """Keep [start, end) seconds; end 0 = to the end. A start beyond the end gives an empty clip."""
    a = min(n_samples(start, rate), x.shape[1])
    b = x.shape[1] if end <= 0 else min(max(n_samples(end, rate), a), x.shape[1])
    return check(x)[:, a:b]


def pad(x: torch.Tensor, rate: int, before: float, after: float) -> torch.Tensor:
    """`x` with `before` and `after` seconds of silence around it."""
    return torch.nn.functional.pad(check(x), (n_samples(before, rate), n_samples(after, rate)))


def fit_length(x: torch.Tensor, rate: int, seconds: float, align: str = "start") -> torch.Tensor:
    """Exactly `seconds` long: cut the end (or the start / both sides) when longer, pad silence when shorter."""
    n = n_samples(seconds, rate)
    have = check(x).shape[1]
    if have == n:
        return x
    if have < n:
        extra = n - have
        lead = {"start": 0, "end": extra, "center": extra // 2}.get(align)
        if lead is None:
            raise AudioError(f"align must be start, end or center, got {align!r}")
        return torch.nn.functional.pad(x, (lead, extra - lead))
    cut = have - n
    lead = {"start": 0, "end": cut, "center": cut // 2}.get(align)
    if lead is None:
        raise AudioError(f"align must be start, end or center, got {align!r}")
    return x[:, lead:lead + n]


# ---- joining ----


def fade_curves(n: int, curve: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(fade-out, fade-in) gains over n samples. Equal-power keeps the summed power of uncorrelated material level."""
    if n <= 0:
        return torch.zeros(0), torch.zeros(0)
    t = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    if curve == "equal_power":
        return torch.cos(t * math.pi / 2).float(), torch.sin(t * math.pi / 2).float()
    if curve == "linear":
        return (1 - t).float(), t.float()
    raise AudioError(f"curve must be equal_power or linear, got {curve!r}")


def crossfade(a: torch.Tensor, b: torch.Tensor, rate: int, seconds: float, curve: str = "equal_power") -> torch.Tensor:
    """a then b, overlapping by `seconds`; the result is len(a) + len(b) - overlap samples long. The overlap is clamped
    to the shorter clip."""
    a, b = match_channels([check(a), check(b)])
    n = min(n_samples(seconds, rate), a.shape[1], b.shape[1])
    if n == 0:
        return torch.cat([a, b], dim=1)
    out_g, in_g = fade_curves(n, curve)
    mid = a[:, a.shape[1] - n:] * out_g + b[:, :n] * in_g
    return torch.cat([a[:, :a.shape[1] - n], mid, b[:, n:]], dim=1)


def concat(parts: list[torch.Tensor], rate: int, seconds: float = 0.0, curve: str = "equal_power") -> torch.Tensor:
    """The parts one after another, as many channels as the widest; `seconds`: how long each crossfades into the next."""
    if not parts:
        raise AudioError("nothing to join")
    parts = match_channels([check(p) for p in parts])
    out = parts[0]
    for p in parts[1:]:
        out = crossfade(out, p, rate, seconds, curve)
    return out


def place_at(x: torch.Tensor, rate: int, offset: float, length: float = 0.0) -> torch.Tensor:
    """Silence of `length` seconds (0 = just long enough) with `x` starting at `offset`; what falls past the end is cut."""
    start = n_samples(offset, rate)
    total = n_samples(length, rate) if length > 0 else start + check(x).shape[1]
    out = torch.zeros(x.shape[0], total, dtype=x.dtype)
    end = min(start + x.shape[1], total)
    if end > start:
        out[:, start:end] = x[:, : end - start]
    return out


def db_to_gain(db: float) -> float:
    return 10.0 ** (float(db) / 20.0)


def mix(parts: list[torch.Tensor], rate: int, *, gains_db: list[float] | None = None, offsets: list[float] | None = None,
        prevent_clip: bool = True) -> torch.Tensor:
    """Sum the parts (each with its gain in dB and start offset in seconds). The result runs to the end of the latest part.
    With prevent_clip, a result above full scale is scaled down as a whole (never changed when it already fits)."""
    if not parts:
        raise AudioError("nothing to mix")
    parts = match_channels([check(p) for p in parts])
    gains_db = gains_db or [0.0] * len(parts)
    offsets = offsets or [0.0] * len(parts)
    starts = [n_samples(o, rate) for o in offsets]
    total = max(s + p.shape[1] for s, p in zip(starts, parts, strict=True))
    out = torch.zeros(parts[0].shape[0], total, dtype=torch.float32)
    for p, g, s in zip(parts, gains_db, starts, strict=True):
        out[:, s:s + p.shape[1]] += p * db_to_gain(g)
    if prevent_clip:
        peak = float(out.abs().max()) if out.numel() else 0.0
        if peak > 1.0:
            out = out / peak
    return out


def gain(x: torch.Tensor, db: float) -> torch.Tensor:
    """`x` louder by `db` decibels (quieter below 0)."""
    return check(x) * db_to_gain(db)


def fade(x: torch.Tensor, rate: int, fade_in: float = 0.0, fade_out: float = 0.0, curve: str = "equal_power") -> torch.Tensor:
    """Fade the start in and the end out; a fade longer than the clip is clamped (fade-in first)."""
    check(x)
    n_in = min(n_samples(fade_in, rate), x.shape[1])
    n_out = min(n_samples(fade_out, rate), x.shape[1] - n_in)
    out = x.clone()
    if n_in:
        out[:, :n_in] *= fade_curves(n_in, curve)[1]
    if n_out:
        out[:, x.shape[1] - n_out:] *= fade_curves(n_out, curve)[0]
    return out


# ---- loudness ----

_SHELF = (3.99984385397, 0.7071752369554193, 1681.9744509555319)
_HIPASS = (0.0, 0.5003270373253953, 38.13547087613982)


def _biquad(kind: str, g_db: float, q: float, fc: float, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """BS.1770 stage filters by bilinear transform of the analog prototypes; at 48 kHz these are the coefficients the
    recommendation tabulates (Brecht De Man's derivation, valid at any rate)."""
    k = math.tan(math.pi * fc / rate)
    d = 1.0 + k / q + k * k
    a = np.array([1.0, 2.0 * (k * k - 1.0) / d, (1.0 - k / q + k * k) / d])
    if kind == "shelf":
        vh = 10.0 ** (g_db / 20.0)
        vb = vh ** 0.499666774155
        b = np.array([(vh + vb * k / q + k * k) / d, 2.0 * (k * k - vh) / d, (vh - vb * k / q + k * k) / d])
    else:
        b = np.array([1.0, -2.0, 1.0])
    return b, a


def k_weight(x: torch.Tensor, rate: int) -> torch.Tensor:
    """BS.1770 pre-filter (high shelf then high pass), coefficients derived for any sample rate."""
    y = check(x).double().numpy()
    for kind, (g_db, q, fc) in (("shelf", _SHELF), ("pass", _HIPASS)):
        b, a = _biquad(kind, g_db, q, fc, rate)
        y = signal.lfilter(b, a, y, axis=1)
    return torch.from_numpy(y)


def integrated_loudness(x: torch.Tensor, rate: int) -> float:
    """Integrated loudness in LUFS (BS.1770-4: 400 ms blocks, 75 % overlap, -70 LUFS absolute and -10 LU relative gates).
    Channels beyond the third are weighted 1.41 (surround); silence reports -70."""
    check(x)
    block, step = int(round(BLOCK_S * rate)), int(round(BLOCK_S * 0.25 * rate))
    if x.shape[1] < block:
        raise AudioError(f"loudness needs at least {BLOCK_S:g} s of audio")
    y = k_weight(x, rate)
    z = y.unfold(1, block, step).pow(2).mean(dim=2)  # [channels, blocks]
    w = torch.tensor([1.0, 1.0, 1.0, 1.41, 1.41][: z.shape[0]] + [1.0] * max(z.shape[0] - 5, 0), dtype=torch.float64).unsqueeze(1)
    power = (w * z).sum(dim=0)
    lj = -0.691 + 10.0 * torch.log10(power.clamp_min(1e-30))
    keep = lj > LOUDNESS_FLOOR
    if not bool(keep.any()):
        return LOUDNESS_FLOOR
    rel = -0.691 + 10.0 * math.log10(float(power[keep].mean())) - 10.0
    keep = keep & (lj > rel)
    if not bool(keep.any()):
        return LOUDNESS_FLOOR
    return -0.691 + 10.0 * math.log10(float((w * z[:, keep]).sum(dim=0).mean()))


def sample_peak_db(x: torch.Tensor) -> float:
    """The loudest sample in dB of full scale; minus infinity for silence."""
    peak = float(check(x).abs().max()) if x.numel() else 0.0
    return 20.0 * math.log10(peak) if peak > 0 else -math.inf


def true_peak_db(x: torch.Tensor, rate: int = 48000) -> float:
    """Peak of the signal reconstructed at 4x oversampling (dBTP)."""
    check(x)
    if x.numel() == 0:
        return -math.inf
    y = signal.resample_poly(x.double().numpy(), 4, 1, axis=1)
    peak = float(np.abs(y).max())
    return 20.0 * math.log10(peak) if peak > 0 else -math.inf


def normalize(x: torch.Tensor, rate: int, mode: str = "peak", target: float = -1.0, true_peak_ceiling: float = -1.0) -> tuple[torch.Tensor, float]:
    """Scale to `target` (dBFS for peak mode, LUFS for lufs mode). In lufs mode the gain is reduced when the true peak
    would pass `true_peak_ceiling` dBTP. Returns (audio, applied gain in dB); silence is returned unchanged."""
    check(x)
    if mode == "peak":
        cur = sample_peak_db(x)
        if not math.isfinite(cur):
            return x, 0.0
        db = target - cur
    elif mode == "lufs":
        cur = integrated_loudness(x, rate)
        if cur <= LOUDNESS_FLOOR:
            return x, 0.0
        db = target - cur
        tp = true_peak_db(x, rate)
        if math.isfinite(tp) and tp + db > true_peak_ceiling:
            db = true_peak_ceiling - tp
    else:
        raise AudioError(f"mode must be peak or lufs, got {mode!r}")
    return x * db_to_gain(db), db


def fit_audio(audio: g.AudioValue | None, frames: int, fps: float) -> g.AudioValue | None:
    """The audio of a clip of `frames` frames: cut or padded with silence to `round(frames * rate / fps)` samples at its own rate."""
    if audio is None:
        return None
    w = audio.waveform if audio.waveform.ndim == 3 else audio.waveform.reshape(1, -1, audio.waveform.shape[-1])
    want = max(1, round(int(frames) * int(audio.sample_rate) / float(fps)))
    have = int(w.shape[-1])
    if have > want:
        w = w[..., :want]
    elif have < want:
        w = torch.cat([w, w.new_zeros(*w.shape[:-1], want - have)], dim=-1)
    return g.AudioValue(waveform=w.contiguous(), sample_rate=int(audio.sample_rate), labels=audio.labels)
