"""One-step super-resolution of one picture, as the release's `KandinskyImageSRPipeline` (2.0) and `fast.run_flash` (Flash).

The FLUX.1 VAE latent of the bicubic-upscaled picture (the mean times 0.3611, no shift: the release's scaling) is moved by
one flow step, `z - t * v`, at the t that the scale and creativity pick, and decoded.

- 2.0 works in 1024 px output tiles (128 x 128 latents, the size its tables were baked for) that overlap by 25 % of the
  input tile; each input tile is upscaled on its own, encoded, corrected, decoded and blended in with a Hann window that
  stays flat towards the picture's edges.
- Flash upscales the whole picture, pads it to a multiple of 16 px and at least 496 px, encodes it in overlapping VAE
  patches blended the same way, corrects the whole latent in one pass (its attention is local), decodes it in patches and
  pulls the low frequencies of the colour back to the upscaled input (wavelet correction).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F

from graft_restore.kandinsky_sr.config import MIN_SIDE, SPATIAL, TILE

Fn = Callable[[torch.Tensor], torch.Tensor]


def tile_positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def window(h: int, w: int, *, top: bool, bottom: bool, left: bool, right: bool, device=None) -> torch.Tensor:
    """The release's boundary-aware Hann window: a raised cosine, flat (1) on the halves that face the picture's edges."""
    wy = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(h, device=device) / h)
    wx = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(w, device=device) / w)
    if top:
        wy[: h // 2] = 1.0
    if bottom:
        wy[h // 2:] = 1.0
    if left:
        wx[: w // 2] = 1.0
    if right:
        wx[w // 2:] = 1.0
    return wy[:, None] * wx[None, :]


def upscale(image: torch.Tensor, factor: int) -> torch.Tensor:
    return image if factor == 1 else F.interpolate(image, scale_factor=factor, mode="bicubic", align_corners=False).clamp(0, 1)


def tiled(predict: Fn, encode: Fn, decode: Fn, image: torch.Tensor, factor: int, t: float, overlap: float,
          step: Callable[[int, int], None] | None = None) -> torch.Tensor:
    """2.0: `[1, 3, H, W]` 0..1 -> `[1, 3, factor H, factor W]` in 1024 px tiles."""
    lq = TILE // factor
    stride = max(1, int(lq * (1.0 - overlap)))
    _, _, h, w = image.shape
    padded = F.pad(image, (0, max(0, lq - w), 0, max(0, lq - h)), mode="replicate") if h < lq or w < lq else image
    tops, lefts = tile_positions(padded.shape[-2], lq, stride), tile_positions(padded.shape[-1], lq, stride)
    out = torch.zeros(1, 3, padded.shape[-2] * factor, padded.shape[-1] * factor)
    weight = torch.zeros(1, 1, *out.shape[-2:])
    total, done = len(tops) * len(lefts), 0
    for r, top in enumerate(tops):
        for c, left in enumerate(lefts):
            tile = padded[:, :, top:top + lq, left:left + lq]
            if factor != 1:
                tile = F.interpolate(tile, size=(TILE, TILE), mode="bicubic", align_corners=False)
            latent = encode(tile.clamp(0, 1))
            picture = decode(latent - t * predict(latent)).float().cpu()
            win = window(TILE, TILE, top=r == 0, bottom=r == len(tops) - 1, left=c == 0, right=c == len(lefts) - 1)[None, None]
            y, x = top * factor, left * factor
            out[:, :, y:y + TILE, x:x + TILE] += picture * win
            weight[:, :, y:y + TILE, x:x + TILE] += win
            done += 1
            if step is not None:
                step(done, total)
    return (out / weight.clamp_min(1e-6))[:, :, : h * factor, : w * factor]


def vae_grid(n: int, side: int, overlap: float) -> tuple[list[int], int]:
    """Starts and length (multiples of 16 px) of the VAE patches along a side of `n` px."""
    if n <= side:
        return [0], n
    count = 1 + math.ceil((n - side) / (side * (1 - overlap)))
    length = min(side, math.ceil((n + (count - 1) * side * overlap) / count / 16) * 16)
    return [round(i * (n - length) / (count - 1) / 16) * 16 for i in range(count)], length


def vae_pass(fn: Fn, tensor: torch.Tensor, side: int, overlap: float, encode: bool) -> torch.Tensor:
    """Run the VAE (`fn`) over overlapping patches of `side` px, blended with boundary-aware Hann windows."""
    src, dst = (1, SPATIAL) if encode else (SPATIAL, 1)
    h, w = (n * src for n in tensor.shape[-2:])
    ys, th = vae_grid(h, side, overlap)
    xs, tw = vae_grid(w, side, overlap)
    if len(ys) == len(xs) == 1:
        return fn(tensor).float().cpu()
    acc = torch.zeros(1, 16 if encode else 3, h // dst, w // dst)
    weights = torch.zeros_like(acc[:, :1])
    for y in ys:
        for x in xs:
            part = fn(tensor[..., y // src:(y + th) // src, x // src:(x + tw) // src]).float().cpu()
            win = window(th // dst, tw // dst, top=y == 0, bottom=y + th == h, left=x == 0, right=x + tw == w)
            rows, cols = slice(y // dst, (y + th) // dst), slice(x // dst, (x + tw) // dst)
            acc[..., rows, cols].addcmul_(part, win)
            weights[..., rows, cols].add_(win)
    return acc.div_(weights.clamp_min_(1e-8))


def wavelet(sr: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """The low frequencies of `ref` under the detail of `sr`: five levels of the undecimated binomial filter."""
    kernel = sr.new_tensor([0.25, 0.5, 0.25])
    kernel = torch.outer(kernel, kernel)[None, None].repeat(3, 1, 1, 1)
    delta = ref - sr
    for r in (1, 2, 4, 8, 16):
        delta = F.conv2d(F.pad(delta, (r,) * 4, mode="replicate"), kernel, dilation=r, groups=3)
    return (sr + delta).clamp_(0, 1)


def flash(predict: Fn, encode: Fn, decode: Fn, image: torch.Tensor, factor: int, t: float, side: int, overlap: float,
          step: Callable[[int, int], None] | None = None) -> torch.Tensor:
    """Flash: `[1, 3, H, W]` 0..1 -> `[1, 3, factor H, factor W]` through one shared latent."""
    ref = upscale(image.float(), factor)
    h, w = ref.shape[-2:]
    padded = F.pad(ref, (0, max(MIN_SIDE - w, (-w) % 16), 0, max(MIN_SIDE - h, (-h) % 16)), mode="replicate")
    latent = vae_pass(encode, padded, side, overlap, True)
    if step is not None:
        step(1, 3)
    corrected = latent - t * predict(latent).float().cpu()
    if step is not None:
        step(2, 3)
    decoded = vae_pass(decode, corrected, side, overlap, False)[..., :h, :w]
    return wavelet(decoded, ref)
