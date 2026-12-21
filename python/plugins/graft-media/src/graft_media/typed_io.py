"""Audio values (graft.AudioValue, [B, C, S] floats) <-> files, over the ffmpeg layer: the typed twins' decode and encode."""

from __future__ import annotations

from pathlib import Path

import graft as g
import numpy as np
import torch

from graft_core.packs import MAX_CHANNELS, read_sound as read_audio  # noqa: F401 - the nodes call it as `typed_io.read_audio`
from graft_media import ffmpeg as ff

def check_audio(audio: g.AudioValue) -> torch.Tensor:
    """The waveform as [C, S] float32 for encoding; a batch of several clips is refused."""
    w = audio.waveform
    if w.ndim == 2:
        w = w.unsqueeze(0)
    if w.ndim != 3 or w.shape[-1] < 1:
        raise g.UserError(f"audio must be [batch, channels, samples] with at least one sample, got {tuple(audio.waveform.shape)}")
    if w.shape[0] != 1:
        raise g.UserError(f"this node takes one audio clip, got a batch of {w.shape[0]}; split the batch first")
    if not 1 <= w.shape[1] <= MAX_CHANNELS:
        raise g.UserError(f"audio has {w.shape[1]} channels; 1 to {MAX_CHANNELS} are supported")
    return w[0].detach().float().cpu().clamp(-1.0, 1.0)


def write_flac(ctx: g.Context, audio: g.AudioValue, out: Path) -> float:
    """Encode the clip losslessly as FLAC at `out`. Returns its length in seconds."""
    w = check_audio(audio)
    channels, samples = int(w.shape[0]), int(w.shape[1])
    argv = [ff.find("ffmpeg"), *ff.BASE, "-y", "-f", "f32le", "-ar", str(int(audio.sample_rate)), "-ac", str(channels), "-i", "pipe:0",
            "-c:a", "flac", "-f", "flac", ff.url(out)]
    with ff.Proc(argv, stdin=True, ctx=ctx) as proc:
        proc.write(memoryview(np.ascontiguousarray(w.t().numpy().astype("<f4", copy=False))))
        proc.close_stdin()
        proc.finish("encoding the audio", ctx)
    return samples / float(audio.sample_rate)
