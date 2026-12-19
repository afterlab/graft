"""Audio values (graft.AudioValue, [B, C, S] floats) <-> files, over the ffmpeg layer: the typed twins' decode and encode."""

from __future__ import annotations

from pathlib import Path

import graft as g
import numpy as np
import torch

from graft_media import audio_io
from graft_media import ffmpeg as ff

MAX_PCM_BYTES = 1 << 30  # 1 GiB of float32 samples (about 1.5 hours of stereo at 48 kHz) per decoded track
MAX_CHANNELS = 8


def read_audio(ctx: g.Context, src: Path, *, start: float = 0.0, duration: float = 0.0, rate: int = 0) -> g.AudioValue:
    """Decode the first audio stream of `src` (a video's sound too) in the range to float32 [1, C, S]; `rate` > 0 resamples."""
    info = ff.probe(src, ctx)
    if not info.has_audio:
        raise g.UserError(f"{src.name!r} has no audio stream")
    channels = min(max(info.channels, 1), MAX_CHANNELS)
    out_rate = int(rate) if rate and rate > 0 else int(info.sample_rate)
    argv = [ff.find("ffmpeg"), *ff.BASE, *audio_io._range(start, duration), *ff.INPUT_OPTS, "-i", ff.url(src), "-map", "0:a:0", "-vn", "-sn",
            "-ac", str(channels), "-ar", str(out_rate), "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"]
    with ff.Proc(argv, capture=True, ctx=ctx) as proc:
        data = proc.read_all(MAX_PCM_BYTES)
        proc.finish("decoding the audio", ctx)
    usable = len(data) // (4 * channels) * (4 * channels)
    if not usable:
        raise g.UserError(f"no audio was decoded from {src.name!r} (start past the end?)")
    pcm = torch.from_numpy(np.frombuffer(data[:usable], dtype="<f4").copy()).reshape(-1, channels).t().contiguous()
    return g.AudioValue(waveform=pcm.unsqueeze(0), sample_rate=out_rate)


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
