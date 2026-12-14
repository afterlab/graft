"""Absolute music-token, latent and PCM coordinates of a streamed song: which window renders next, how much of its
audio is stable, and the crossfade into the next window.

Ported from ACE-Music/ACE-Music-V1-Flash (Apache-2.0), `acemusic/timeline.py` (the retake fork is not ported).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

FRAME_RATE = 25
SAMPLE_RATE = 48_000
SAMPLES_PER_FRAME = SAMPLE_RATE // FRAME_RATE
CONTEXT = 256  # frames a later window renders again so it continues the audio already heard
HOP = 512  # new frames per later window
WINDOW_FRAMES = CONTEXT + HOP  # 768 frames, 30.72 s
LATENT_DIM = 128
REDO = (12, 16, 32)


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    overlap: int
    redo: int
    final: bool

    @property
    def locked(self) -> int:
        return self.overlap - self.redo

    @property
    def stable_pcm_end(self) -> int:
        """Absolute sample boundary safe to publish before the next window arrives."""
        stable = self.end if self.final else max(0, self.end - CONTEXT)
        return stable * SAMPLES_PER_FRAME


class Timeline:
    """Stable PCM is published once; the editable tail of a window waits for the next one."""

    def __init__(self, redo: int = 16, *, fixed_window: bool = False):
        if redo not in REDO:
            raise ValueError("redo must be 12, 16 or 32 frames")
        self.redo = redo
        self.fixed_window = fixed_window
        self.latent = torch.empty((0, LATENT_DIM))
        self.committed = 0
        self.pending = torch.empty((0, 2))

    def next_window(self, available: int, closed: bool) -> Window | None:
        """The next window once its tokens exist (or the source has ended)."""
        previous = len(self.latent)
        if available <= previous:
            return None
        overlap = min(previous, CONTEXT)
        target = previous - overlap + WINDOW_FRAMES if self.fixed_window else (previous + HOP if previous else CONTEXT)
        if not closed and available < target:
            return None
        end = min(available, target)
        return Window(previous - overlap, end, overlap, min(overlap, self.redo), closed and end == available)

    def reference(self, window: Window) -> torch.Tensor:
        return self.latent[window.start: window.start + window.overlap].clone()

    def accept(self, window: Window, latent: torch.Tensor, pcm: torch.Tensor, *, pcm_start: int = 0) -> tuple[int, torch.Tensor]:
        """Blend the window's audio into the pending tail at absolute positions; returns (first sample, stable PCM)."""
        if len(self.latent) != window.start + window.overlap:
            raise ValueError("stale DiT window")
        length = window.end - window.start
        expected = length * SAMPLES_PER_FRAME
        if latent.shape != (length, LATENT_DIM) or pcm.shape != (expected - pcm_start, 2):
            raise ValueError(f"invalid latent {tuple(latent.shape)} or decoded range {tuple(pcm.shape)}")
        if not torch.isfinite(latent).all() or not torch.isfinite(pcm).all():
            raise ValueError("non-finite latent or audio")
        offset = self.committed - window.start * SAMPLES_PER_FRAME - pcm_start
        if not 0 <= offset <= len(pcm):
            raise ValueError("decoded window does not cover the next sample")
        continuation = pcm[offset:].float().clone()
        fade = min(len(self.pending), len(continuation))
        if fade:
            weight = torch.linspace(0, 1, fade)[:, None]
            continuation[:fade] = (1 - weight) * self.pending[:fade] + weight * continuation[:fade]
        count = min(len(continuation), max(0, window.stable_pcm_end - self.committed))
        begin = self.committed
        self.committed += count
        self.pending = continuation[count:]
        self.latent = torch.cat((self.latent[: window.start], latent.float()))
        return begin, continuation[:count]

    def finish(self) -> tuple[int, torch.Tensor]:
        begin, pcm = self.committed, self.pending
        self.committed += len(pcm)
        self.pending = torch.empty((0, 2))
        return begin, pcm
