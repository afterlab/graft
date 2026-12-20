"""Stable Audio 3 sampling: the release's log-SNR schedule with the ping-pong sampler of the distilled models (predict the clean
latent, re-noise it to the next sigma with fresh noise) or plain Euler with classifier-free guidance for the base models, and
the local-additive condition (mask, masked latent) that carries audio to keep for inpainting and continuation."""

from __future__ import annotations

import math
from collections.abc import Callable

import graft as g
import torch

from graft_core.toolkit.sampling import cfg_mix

from graft_music.stable_audio3 import dit, vae

MODES = ["text2audio", "audio2audio", "inpaint", "continue"]
RATE = vae.SAMPLE_RATE / vae.RATIO


def frames_for(seconds: float) -> int:
    return max(1, math.ceil(float(seconds) * vae.SAMPLE_RATE / vae.RATIO))


def local_condition(frames: int, batch: int, latents: torch.Tensor | None = None, keep: torch.Tensor | None = None) -> torch.Tensor:
    """`[B, 257, T]`: channel 0 is the mask (1 = keep this frame of the source, 0 = generate it), the rest the source latents
    where kept (zero elsewhere). No source: all zeros, the plain generation condition."""
    out = torch.zeros(batch, 1 + vae.CHANNELS, frames)
    if latents is None:
        return out
    z = latents[..., :frames]
    k = keep[..., :frames] if keep is not None else torch.ones(1, 1, z.shape[-1])
    m = torch.zeros(1, 1, frames)
    m[..., : k.shape[-1]] = k
    zz = torch.zeros(1, vae.CHANNELS, frames)
    zz[..., : z.shape[-1]] = z[:1]
    out[:, :1] = m
    out[:, 1:] = zz * m
    return out


def keep_mask(frames: int, start: float, end: float) -> torch.Tensor:
    """`[1, 1, T]` with 0 for the frames of `start`..`end` seconds (`end` <= 0: to the end), 1 elsewhere."""
    m = torch.ones(1, 1, frames)
    a = min(max(int(float(start) * vae.SAMPLE_RATE / vae.RATIO), 0), frames)
    b = frames if float(end) <= 0 else min(int(float(end) * vae.SAMPLE_RATE / vae.RATIO), frames)
    if b <= a:
        raise ValueError(f"the region {start:g}-{end:g} s covers no latent frame (the audio is {frames / RATE:.2f} s)")
    m[..., a:b] = 0.0
    return m


@torch.inference_mode()
def sample(net: dit.Network, pos: tuple[torch.Tensor, torch.Tensor], neg: tuple[torch.Tensor, torch.Tensor] | None, x: torch.Tensor,
           sigmas: list[float], *, local: torch.Tensor | None = None, cfg: float = 1.0, pingpong: bool = True, seed: int = 0,
           check: Callable | None = None, progress: Callable[[int, int], None] | None = None) -> torch.Tensor:
    """Denoise `x` (`[B, 256, T]`, float32) over `sigmas` (each followed by the next; the last by 0). `pos` / `neg` are
    `Network.context` results (context `[1, L, 768]`, duration `[1, 768]`); `neg` is used when `cfg` > 1."""
    dev, dt = g.module_device(net), next(net.parameters()).dtype
    b = x.shape[0]
    x = x.to(dev, torch.float32)
    loc = None if local is None else local.to(dev, dt)
    guided = cfg > 1.0 and neg is not None
    ctxs = [pos[0]] if not guided else [neg[0], pos[0]]
    width = max(c.shape[1] for c in ctxs)
    if guided and ctxs[0].shape[1] != ctxs[1].shape[1]:  # both are 256 text positions + 1 when the file pads; else pad with the last token
        ctxs = [torch.cat([c, c[:, -1:].expand(-1, width - c.shape[1], -1)], dim=1) if c.shape[1] < width else c for c in ctxs]
    context = torch.cat([c.expand(b, -1, -1) for c in ctxs]).to(dev, dt)
    dur = torch.cat([pos[1].expand(b, -1)] * len(ctxs)).to(dev, dt)
    lc = None if loc is None else torch.cat([loc] * len(ctxs))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1)
    total = len(sigmas)
    for i, s in enumerate(sigmas):
        sn = sigmas[i + 1] if i + 1 < total else 0.0
        xin = torch.cat([x] * len(ctxs)).to(dt)
        t = torch.full((xin.shape[0],), float(s), device=dev)
        v = net.dit(xin, t, context, dur, lc).float()
        if guided:
            vu, vc = v.chunk(2)
            v = cfg_mix(vc, vu, float(cfg))
        if pingpong:
            x0 = x - s * v
            noise = torch.randn(x.shape, generator=gen, dtype=torch.float32).to(dev)
            x = (1.0 - sn) * x0 + sn * noise
        else:
            x = x + (sn - s) * v
        if check is not None:
            check()
        if progress is not None:
            progress(i + 1, total)
    return x.cpu()
