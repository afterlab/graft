"""Audio plumbing shared by the separation nodes: Audio values to model input and back, and the chunked overlap-add."""

from __future__ import annotations

from collections.abc import Callable

import graft as g
import torch
import torch.nn.functional as F

from graft_core.toolkit import audio as ops

RATE = 44100


def to_model_input(audio: g.AudioValue) -> torch.Tensor:
    """[2, samples] float32 at 44.1 kHz: a mono clip is duplicated, a clip with more channels keeps its first two."""
    w = audio.waveform
    if w.ndim == 2:
        w = w.unsqueeze(0)
    if w.ndim != 3 or w.shape[-1] < 1:
        raise g.UserError(f"audio must be [batch, channels, samples] with at least one sample, got {tuple(audio.waveform.shape)}")
    if w.shape[0] != 1:
        raise g.UserError(f"this node takes one audio clip, got a batch of {w.shape[0]}; split the batch first")
    x = w[0].detach().float().cpu()
    x = x.repeat(2, 1) if x.shape[0] == 1 else x[:2]
    return ops.resample(x, int(audio.sample_rate), RATE).contiguous()


def audio_value(x: torch.Tensor) -> g.AudioValue:
    return g.AudioValue(waveform=x.float().unsqueeze(0).contiguous(), sample_rate=RATE)


def windowing(size: int, fade: int, device) -> torch.Tensor:
    w = torch.ones(size, device=device)
    w[-fade:] *= torch.linspace(1, 0, fade, device=device)
    w[:fade] *= torch.linspace(0, 1, fade, device=device)
    return w


def demix(run: Callable[[torch.Tensor], torch.Tensor], mix: torch.Tensor, *, chunk: int, overlap: int, device,
          cancel: Callable[[], None], progress: Callable[[int, int], None] | None = None) -> torch.Tensor:
    """Run a model that maps [1, 2, chunk] to a stem of the same shape over a long clip: chunks every chunk/overlap samples,
    reflect-padded edges, a fade window on every chunk but the first and last edge, summed and divided by the summed windows."""
    step = max(1, chunk // max(1, overlap))
    border = chunk - step
    length = mix.shape[-1]
    padded = length > 2 * border and border > 0
    if padded:
        mix = F.pad(mix, (border, border), mode="reflect")
    total = mix.shape[-1]
    fade = max(1, chunk // 10)
    window = windowing(chunk, fade, device)
    acc = torch.zeros(mix.shape, device=device)
    cnt = torch.zeros(mix.shape, device=device)
    starts = list(range(0, total, step))
    for n, i in enumerate(starts):
        cancel()
        part = mix[:, i : i + chunk].to(device)
        got = part.shape[-1]
        if got < chunk:
            part = F.pad(part, (0, chunk - got), mode="reflect" if got > chunk // 2 + 1 else "constant")
        out = run(part.unsqueeze(0))[0].float()
        w = window.clone()
        if i == 0:
            w[:fade] = 1
        elif i + chunk >= total:
            w[-fade:] = 1
        acc[:, i : i + got] += out[:, :got] * w[:got]
        cnt[:, i : i + got] += w[:got]
        if progress:
            progress(n + 1, len(starts))
    est = torch.nan_to_num(acc / cnt.clamp(min=1e-8)).cpu()
    return est[:, border:-border] if padded else est
