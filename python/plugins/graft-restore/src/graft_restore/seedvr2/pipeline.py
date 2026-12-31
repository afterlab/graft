"""SeedVR2 restoration of one clip (or one image): resize to the target size, encode, one Euler step of the transformer
from pure noise conditioned on the encoded input, decode, colour fix.

The release's inference (`projects/inference_seedvr2_*.py`, `projects/video_diffusion_sr/infer.py`): bicubic resize to the
target, values to -1..1, frames padded to 1 + 4n by repeating the last one, VAE latent (posterior sample) times 0.9152 as
the condition with a mask channel of ones, noise in front, one step at t = 1000 with the v (x_T - x_0) prediction, so
x_0 = noise - v; decode; the wavelet colour fix against the resized input. The release crops the size to a multiple of
16; here the frames are padded (edge replicated) to a multiple of 16 and the result cropped back, so nothing is lost.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import AbstractContextManager

import graft as g
import torch
import torch.nn.functional as F

from graft_core.toolkit.sampling import cfg_mix

from graft_restore.seedvr2.config import TIMESTEP, VAE_SCALE, VAE_SPATIAL, VAE_TEMPORAL
from graft_restore.seedvr2.vae import workspace

COLOR_FIX = ("wavelet", "adain", "none")
TILES = (1024, 896, 768, 640, 512, 384, 256)  # VAE tiles tried when the asked size does not fit the card
NoiseFn = Callable[[tuple[int, ...], str], torch.Tensor]  # (shape, purpose) -> float32 CPU noise


def target_size(h: int, w: int, scale: float, resolution: int) -> tuple[int, int]:
    """Output size: `resolution` > 0 sets the short side (aspect kept), else `scale` times the input."""
    if resolution > 0:
        s = resolution / min(h, w)
    else:
        s = scale
    return max(16, round(h * s)), max(16, round(w * s))


def resize(frames: torch.Tensor, th: int, tw: int) -> torch.Tensor:
    """`[F, H, W, 3]` 0..1 -> `[F, th, tw, 3]`, bicubic with antialiasing (torchvision's tensor resize), clamped."""
    if frames.shape[1:3] == (th, tw):
        return frames.clamp(0, 1)
    x = frames.permute(0, 3, 1, 2)
    y = torch.cat([F.interpolate(c, size=(th, tw), mode="bicubic", antialias=True, align_corners=False) for c in x.split(8)])
    return y.clamp(0, 1).permute(0, 2, 3, 1)


def pad_frames(t: int) -> int:
    """Frames after padding a clip of `t` to 1 + 4n (one image stays one frame)."""
    if t == 1:
        return 1
    return t + (-(t - 1)) % VAE_TEMPORAL if t > VAE_TEMPORAL else VAE_TEMPORAL + 1


def to_model(frames: torch.Tensor, multiple: int = 16) -> torch.Tensor:
    """`[F, H, W, 3]` 0..1 -> `[1, 3, T, Hp, Wp]` -1..1: last frame repeated to 1 + 4n frames, edges replicated to a multiple."""
    t, h, w, _ = frames.shape
    x = frames.permute(3, 0, 1, 2)[None] * 2.0 - 1.0
    pt = pad_frames(t) - t
    if pt:
        x = torch.cat([x, x[:, :, -1:].expand(-1, -1, pt, -1, -1)], dim=2)
    ph, pw = (-h) % multiple, (-w) % multiple
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph, 0, 0), mode="replicate")
    return x


def shift_timestep(t: float, latent_shape: tuple[int, int, int]) -> float:
    """The release's resolution-dependent shift of a timestep (used only for the optional input noise)."""
    lt, lh, lw = latent_shape
    frames, area = (lt - 1) * VAE_TEMPORAL + 1, (lh * VAE_SPATIAL) * (lw * VAE_SPATIAL)

    def line(x1, y1, x2, y2, x):
        m = (y2 - y1) / (x2 - x1)
        return m * x + (y1 - m * x1)

    shift = line(256 * 256 * 37, 1.0, 1280 * 720 * 145, 5.0, area * frames) if frames > 1 else line(256 * 256, 1.0, 1024 * 1024, 3.2, area)
    u = t / TIMESTEP
    return TIMESTEP * shift * u / (1 + (shift - 1) * u)


# ------------------------------------------------------------------------------------------------------------- tiled VAE


def fit_tile(height: int, width: int, frames: int, tile: int, fits: Callable[[int], bool], itemsize: int = 2) -> int:
    """The VAE tile for a clip: `tile` (0 = whole frames) when `fits(activation bytes)` says so, else the largest of
    `TILES` that fits, at worst the smallest."""
    h, w, t = height + (-height) % 16, width + (-width) % 16, pad_frames(frames)

    def size(n: int) -> int:
        return workspace(min(h, n or h), min(w, n or w), t, itemsize)

    tile = tile if 0 < tile < max(h, w) else 0
    if fits(size(tile)):
        return tile
    smaller = [n for n in TILES if n < (tile or max(h, w))]
    return next((n for n in smaller if fits(size(n))), smaller[-1] if smaller else tile)


def _spans(n: int, tile: int, overlap: int) -> list[tuple[int, int]]:
    if tile <= 0 or n <= tile:
        return [(0, n)]
    step = max(1, tile - overlap)
    count = math.ceil((n - overlap) / step)
    starts = sorted({min(i * step, n - tile) for i in range(count)})
    return [(s, s + tile) for s in starts]


def _ramp(n: int, start: int, end: int, overlap: int, total: int, device) -> torch.Tensor:
    w = torch.ones(end - start, device=device)
    if overlap > 0:
        r = torch.arange(1, overlap + 1, device=device, dtype=torch.float32) / (overlap + 1)
        k = min(overlap, end - start)
        if start > 0:
            w[:k] = torch.minimum(w[:k], r[:k])
        if end < total:
            w[-k:] = torch.minimum(w[-k:], r[:k].flip(0))
    return w


def _tiled(fn, x: torch.Tensor, tile: int, overlap: int, factor: int, out_channels: list[int]) -> list[torch.Tensor]:
    """Run `fn` over overlapping spatial tiles of `x` `[B, C, T, H, W]` (tile/overlap in x's units), blending the outputs
    (each scaled by `factor` spatially) with linear ramps. `fn` returns a tuple of tensors."""
    H, W = x.shape[-2:]
    hs, ws = _spans(H, tile, overlap), _spans(W, tile, overlap)
    if len(hs) == 1 and len(ws) == 1:
        return list(fn(x))
    outs, weight = None, None
    for h0, h1 in hs:
        for w0, w1 in ws:
            parts = fn(x[..., h0:h1, w0:w1])
            if outs is None:
                b, _, t = parts[0].shape[:3]
                outs = [torch.zeros(b, c, t, H * factor, W * factor, dtype=torch.float32, device=parts[0].device) for c in out_channels]
                weight = torch.zeros(1, 1, 1, H * factor, W * factor, dtype=torch.float32, device=parts[0].device)
            wy = _ramp(h1 - h0, h0 * factor, h1 * factor, overlap * factor, H * factor, parts[0].device)
            wx = _ramp(w1 - w0, w0 * factor, w1 * factor, overlap * factor, W * factor, parts[0].device)
            wgt = (wy[:, None] * wx[None, :])[None, None, None]
            for o, p in zip(outs, parts):
                o[..., h0 * factor:h1 * factor, w0 * factor:w1 * factor] += p.float() * wgt
            weight[..., h0 * factor:h1 * factor, w0 * factor:w1 * factor] += wgt
    return [o / weight for o in outs]


def encode(vae, x: torch.Tensor, noise: NoiseFn, tile: int = 0, overlap: int = 0) -> torch.Tensor:
    """`[1, 3, T, H, W]` -1..1 -> the scaled condition latent `[T', H/8, W/8, 16]` (channels-last). `tile`/`overlap` in px."""
    dtype, device = _vae_dtype(vae), _device(vae)
    if tile:
        mean, std = _encode_tiled_latent(vae, x, tile // VAE_SPATIAL, overlap // VAE_SPATIAL, device, dtype)
    else:
        mean, std = vae.encode(x.to(device, dtype))
    eps = noise(tuple(mean.shape), "vae").to(mean.device, torch.float32)
    z = mean.float() + std.float() * eps
    return (z[0].permute(1, 2, 3, 0) * VAE_SCALE).contiguous()


def _encode_tiled_latent(vae, x, t8, o8, device, dtype):
    """Tiles laid out on the latent grid (pixel tiles are 8x the latent ones, aligned to 8 px)."""
    H, W = x.shape[-2] // VAE_SPATIAL, x.shape[-1] // VAE_SPATIAL
    hs, ws = _spans(H, t8, o8), _spans(W, t8, o8)
    mean = std = weight = None
    for h0, h1 in hs:
        for w0, w1 in ws:
            m, s = vae.encode(x[..., h0 * 8:h1 * 8, w0 * 8:w1 * 8].to(device, dtype))
            if mean is None:
                mean = torch.zeros(*m.shape[:3], H, W, device=m.device)
                std = torch.zeros_like(mean)
                weight = torch.zeros(1, 1, 1, H, W, device=m.device)
            wgt = (_ramp(h1 - h0, h0, h1, o8, H, m.device)[:, None] * _ramp(w1 - w0, w0, w1, o8, W, m.device)[None])[None, None, None]
            mean[..., h0:h1, w0:w1] += m.float() * wgt
            std[..., h0:h1, w0:w1] += s.float() * wgt
            weight[..., h0:h1, w0:w1] += wgt
    return mean / weight, std / weight


def decode(vae, z: torch.Tensor, tile: int = 0, overlap: int = 0) -> torch.Tensor:
    """Channels-last scaled latent `[T', h, w, 16]` -> `[1, 3, T, 8h, 8w]` float32 in about -1..1 (`tile`/`overlap` in px)."""
    dtype, device = _vae_dtype(vae), _device(vae)
    lat = (z.float() / VAE_SCALE).permute(3, 0, 1, 2)[None].to(device, dtype)
    t8, o8 = tile // VAE_SPATIAL, overlap // VAE_SPATIAL
    if not tile:
        return vae.decode(lat).float()
    return _tiled(lambda part: (vae.decode(part),), lat, t8, o8, VAE_SPATIAL, [3])[0]


def _vae_dtype(vae) -> torch.dtype:
    return next(vae.decoder.parameters()).dtype


def _device(module) -> torch.device:
    return g.module_device(module)


# --------------------------------------------------------------------------------------------------------------- one step


def restore(stage: Callable[[str], AbstractContextManager], frames: torch.Tensor, *, noise: NoiseFn, guidance: float = 1.0, input_noise: float = 0.0, tile: int = 0,
            overlap: int = 128) -> torch.Tensor:
    """One clip `[F, th, tw, 3]` 0..1, already at the target size -> the restored clip, same shape, 0..1 (before colour fix).
    `stage("encode" | "transformer" | "decode")` gives the network of that step (the VAE, the transformer, the VAE) for the
    length of a `with` block, so a small card holds one of them at a time."""
    f, th, tw, _ = frames.shape
    with stage("encode") as vae:
        cond = encode(vae, to_model(frames), noise, tile, overlap)
    lt, lh, lw, lc = cond.shape
    if input_noise > 0:
        t = shift_timestep(TIMESTEP * float(input_noise), (lt, lh, lw))
        aug = noise(tuple(cond.shape), "input").to(cond.device)
        cond = (1 - t / TIMESTEP) * cond + (t / TIMESTEP) * aug
    with stage("transformer") as dit:
        device = _device(dit)
        x_t = noise((lt, lh, lw, lc), "sample").to(device)
        vid = torch.cat([x_t, cond.to(device), torch.ones(lt, lh, lw, 1, device=device)], dim=-1)
        pred = dit(vid, dit.positive.to(device), TIMESTEP).float()
        if guidance != 1.0:
            neg = dit(vid, dit.negative.to(device), TIMESTEP).float()
            pred = cfg_mix(pred, neg, guidance)
        x0 = x_t - pred  # v = x_T - x_0 at t = T
        del vid, pred, cond
    with stage("decode") as vae:
        y = decode(vae, x0, tile, overlap)[0]  # [3, T, H, W]
        y = y[:, :f, :th, :tw].permute(1, 2, 3, 0)
        return ((y + 1.0) / 2.0).clamp(0, 1).cpu()


# ------------------------------------------------------------------------------------------------------------- colour fix


def _blur(x: torch.Tensor, radius: int) -> torch.Tensor:
    k = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=x.dtype, device=x.device) / 16
    c = x.shape[1]
    x = F.pad(x, (radius,) * 4, mode="replicate")
    return F.conv2d(x, k.expand(c, 1, 3, 3), groups=c, dilation=radius)


def _split(x: torch.Tensor, levels: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    """(high, low) frequencies: a dilated 3x3 binomial blur at radius 1, 2, 4, 8, 16; low is the last blur."""
    high = torch.zeros_like(x)
    for i in range(levels):
        low = _blur(x, 2 ** i)
        high += x - low
        x = low
    return high, x


def color_fix(out: torch.Tensor, ref: torch.Tensor, mode: str) -> torch.Tensor:
    """`[F, H, W, 3]` 0..1 each. wavelet: the output's high frequencies over the reference's low ones (the release's
    wavelet reconstruction); adain: the output's per-channel mean and spread matched to the reference; none: as is."""
    if mode == "none":
        return out
    if mode not in COLOR_FIX:
        raise ValueError(f"color fix must be one of {COLOR_FIX}, got {mode!r}")
    res = []
    for o, r in zip(out.split(4), ref.split(4)):
        o, r = o.permute(0, 3, 1, 2).float(), r.permute(0, 3, 1, 2).float()
        if mode == "wavelet":
            y = _split(o)[0] + _split(r)[1]
        else:
            om, os_ = o.mean((2, 3), keepdim=True), o.std((2, 3), keepdim=True)
            rm, rs = r.mean((2, 3), keepdim=True), r.std((2, 3), keepdim=True)
            y = (o - om) / os_.clamp_min(1e-6) * rs + rm
        res.append(y.clamp(0, 1).permute(0, 2, 3, 1))
    return torch.cat(res)
