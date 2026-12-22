"""OmniVoice's audio clean-up in numpy: silence removal (the same decisions as the authors' pydub calls, on 16-bit samples), fades and
padding, and the join of the pieces of long speech. Follows k2-fsa/OmniVoice (Apache-2.0) utils/audio.py; pydub is not needed."""

from __future__ import annotations

import math

import numpy as np

THRESHOLD_DB = -50.0
PEAK = 32768.0


def _int16(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.float32) * PEAK).clip(-32768, 32767).astype(np.int16)


class _Clip:
    """A mono 16-bit clip with millisecond positions, as pydub's AudioSegment measures them."""

    def __init__(self, samples: np.ndarray, rate: int):
        self.rate = int(rate)
        self.x = samples
        self.cum = np.concatenate([[0.0], np.cumsum(samples.astype(np.float64) ** 2)])

    def frames(self, ms: float) -> int:
        return int(ms * self.rate / 1000)

    @property
    def length_ms(self) -> int:
        return round(1000 * self.x.shape[0] / self.rate)

    def rms(self, start_ms: float, end_ms: float) -> int:
        """audioop.rms of the slice: the root of the mean square, truncated to a whole number."""
        a = max(0, min(self.frames(start_ms), self.x.shape[0]))
        b = max(0, min(self.frames(end_ms), self.x.shape[0]))
        if b <= a:
            return 0
        return int(math.sqrt((self.cum[b] - self.cum[a]) / (b - a)))

    def db(self, start_ms: float, end_ms: float) -> float:
        r = self.rms(start_ms, end_ms)
        return -math.inf if r == 0 else 20.0 * math.log10(r / PEAK)

    def cut(self, start_ms: float, end_ms: float | None = None) -> np.ndarray:
        a = max(0, self.frames(start_ms))
        b = self.x.shape[0] if end_ms is None else max(0, self.frames(end_ms))
        return self.x[a:b]


def _detect_silence(clip: _Clip, min_len: int, seek: int) -> list[list[int]]:
    """Ranges (ms) where every `min_len` ms window is at or under the threshold (pydub.silence.detect_silence)."""
    total = clip.length_ms
    if total < min_len:
        return []
    limit = 10 ** (THRESHOLD_DB / 20) * PEAK
    last = total - min_len
    starts = list(range(0, last + 1, seek))
    if last % seek:
        starts.append(last)
    silent = [i for i in starts if clip.rms(i, i + min_len) <= limit]
    if not silent:
        return []
    ranges: list[list[int]] = []
    prev = begin = silent[0]
    for i in silent[1:]:
        if not (i == prev + seek) and i > prev + min_len:
            ranges.append([begin, prev + min_len])
            begin = i
        prev = i
    ranges.append([begin, prev + min_len])
    return ranges


def _detect_nonsilent(clip: _Clip, min_len: int, seek: int) -> list[list[int]]:
    silent = _detect_silence(clip, min_len, seek)
    total = clip.length_ms
    if not silent:
        return [[0, total]]
    if silent[0][0] == 0 and silent[0][1] == total:
        return []
    out, prev_end = [], 0
    for start, end in silent:
        out.append([prev_end, start])
        prev_end = end
    if end != total:
        out.append([prev_end, total])
    if out[0] == [0, 0]:
        out.pop(0)
    return out


def _split_on_silence(clip: _Clip, min_len: int, keep: int, seek: int) -> list[np.ndarray]:
    total = clip.length_ms
    ranges = [[s - keep, e + keep] for s, e in _detect_nonsilent(clip, min_len, seek)]
    for a, b in zip(ranges, ranges[1:]):
        if b[0] < a[1]:
            a[1] = (a[1] + b[0]) // 2
            b[0] = a[1]
    return [clip.cut(max(s, 0), min(e, total)) for s, e in ranges]


def _leading_silence(clip: _Clip, chunk: int = 10) -> int:
    trim = 0
    total = clip.length_ms
    while trim < total and clip.db(trim, trim + chunk) < THRESHOLD_DB:
        trim += chunk
    return min(trim, total)


def remove_silence(wave: np.ndarray, rate: int, mid_sil: int = 300, lead_sil: int = 100, trail_sil: int = 300) -> np.ndarray:
    """A mono float waveform without the silences in the middle that are longer than `mid_sil` ms (that much silence is kept at each cut),
    and with `lead_sil` / `trail_sil` ms of silence at the ends. Returns float32 on a 16-bit grid, as the authors' code does."""
    x = _int16(wave)
    if mid_sil > 0:
        parts = _split_on_silence(_Clip(x, rate), mid_sil, mid_sil, 10)
        x = np.concatenate(parts) if parts else x[:0]
    clip = _Clip(x, rate)
    x = clip.cut(max(0, _leading_silence(clip) - lead_sil))
    clip = _Clip(x[::-1].copy(), rate)
    x = clip.cut(max(0, _leading_silence(clip) - trail_sil))[::-1]
    return (x.astype(np.float32) / PEAK).copy()


def fade_and_pad(wave: np.ndarray, rate: int, pad: float = 0.1, fade: float = 0.1) -> np.ndarray:
    """Fade the ends in and out over `fade` seconds (at most half the clip) and pad both sides with `pad` seconds of silence."""
    if wave.shape[-1] == 0:
        return wave
    out = wave.astype(np.float32).copy()
    k = min(int(fade * rate), out.shape[-1] // 2)
    if int(fade * rate) > 0 and k > 0:
        out[:k] *= np.linspace(0, 1, k, dtype=np.float32)
        out[-k:] *= np.linspace(1, 0, k, dtype=np.float32)
    n = int(pad * rate)
    if n > 0:
        silence = np.zeros(n, dtype=out.dtype)
        out = np.concatenate([silence, out, silence])
    return out


def cross_fade(chunks: list[np.ndarray], rate: int, gap: float = 0.3) -> np.ndarray:
    """The pieces of long speech one after the other: each ends with a fade out, then a third of `gap` seconds of silence, then the next
    piece fades in over a third of `gap`."""
    if len(chunks) == 1:
        return chunks[0]
    fade_n = int(gap * rate) // 3
    merged = chunks[0].astype(np.float32).copy()
    for chunk in chunks[1:]:
        out_n = min(fade_n, merged.shape[-1])
        if out_n > 0:
            merged[-out_n:] *= np.linspace(1, 0, out_n, dtype=np.float32)
        nxt = chunk.astype(np.float32).copy()
        in_n = min(fade_n, nxt.shape[-1])
        if in_n > 0:
            nxt[:in_n] *= np.linspace(0, 1, in_n, dtype=np.float32)
        merged = np.concatenate([merged, np.zeros(fade_n, dtype=np.float32), nxt])
    return merged
