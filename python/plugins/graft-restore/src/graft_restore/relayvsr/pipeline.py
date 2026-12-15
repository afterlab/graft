"""RelayVSR collaborative streaming, after kopperx/RelayVSR `refvsr_inference/runtime/streaming.py` (Apache-2.0).

Reference frames are made at every `window - 1`-th frame (0, 15, 30, ... with the default 16) and at the last frame:
the reference model denoises one latent frame from noise in one step, conditioned on the frame and on the reference
frames before it (its KV cache spans the whole video). The decoder then runs over each window of `window` frames, from
one reference to the next, with fresh frame history per window; the first frame of a later window repeats the previous
window's last frame, so it only refreshes the history and is not emitted twice.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from graft_restore.relayvsr.flash import RelayFlash
from graft_restore.relayvsr.wan import RelayWan


def padded(frame: torch.Tensor, stride: int) -> torch.Tensor:
    """`[H, W, 3]` 0..1 -> `[1, 3, H', W']` in -1..1, replicate-padded at the bottom and right to multiples of `stride`."""
    x = frame.permute(2, 0, 1)[None].float() * 2 - 1
    h, w = x.shape[-2:]
    return F.pad(x, (0, (-w) % stride, 0, (-h) % stride), mode="replicate")


def keyframes(total: int, window: int) -> list[tuple[int, int]]:
    """The windows (start, end) of a `total`-frame video: consecutive windows share their end frame."""
    if total < 1:
        return []
    spans, start = [], 0
    while True:
        end = min(start + window - 1, total - 1)
        spans.append((start, end))
        if end >= total - 1:
            return spans
        start = end


def upscale(wan: RelayWan, flash: RelayFlash, frames: torch.Tensor, *, window: int, noise: Callable[[int, tuple[int, ...]], torch.Tensor],
            prompt: torch.Tensor, device: torch.device, on_frame: Callable[[int], None] | None = None) -> torch.Tensor:
    """`frames` `[F, H, W, 3]` 0..1 -> `[F, sH, sW, 3]` 0..1 (float32, on the CPU); `noise(k, shape)` gives reference k's noise."""
    if wan.cfg.scale != flash.cfg.scale:
        raise ValueError(f"the reference model is x{wan.cfg.scale} and the decoder x{flash.cfg.scale}")
    scale, stride = wan.cfg.scale, wan.cfg.stride
    total, h, w = frames.shape[0], frames.shape[1], frames.shape[2]
    out = torch.empty(total, h * scale, w * scale, 3)
    stream = wan.begin(prompt)
    count = 0

    def lr(i: int) -> torch.Tensor:
        return padded(frames[i], stride).to(device)

    def reference(i: int) -> list:
        nonlocal count
        x = lr(i)
        lat_h, lat_w = x.shape[-2] * scale // 16, x.shape[-1] * scale // 16
        z = noise(count, (1, wan.cfg.in_channels, 1, lat_h, lat_w)).to(device=device, dtype=torch.float32)
        count += 1
        latent = z - wan.step(stream, z, x).float()  # one Euler step from sigma 1 to 0
        return flash.prime(latent[:, :, 0])

    spans = keyframes(total, max(2, int(window)))
    start_ref = reference(0)
    for n, (a, b) in enumerate(spans):
        end_ref = start_ref if b == a else reference(b)
        history = None
        for i in range(a, b + 1):
            y, history = flash.decode(lr(i), start_ref, end_ref, history)
            if n == 0 or i > a:
                rgb = ((y[0, :, :h * scale, :w * scale].float() + 1) / 2).clamp(0, 1)
                out[i] = rgb.permute(1, 2, 0).cpu()
                if on_frame is not None:
                    on_frame(i)
        start_ref = end_ref
    return out
