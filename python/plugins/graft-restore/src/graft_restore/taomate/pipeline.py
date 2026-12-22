"""TaoMate-RefVSR's pipeline, written from the release's description (model card, README, project page) and the weight shapes.

1. The clip goes to 24 fps (whole frames dropped or repeated), is edge-padded to the H3 grid (17n+5 frames, sides a multiple
   of 16, of 32 when the scale is 3 and the latent side would be odd) and encoded once with the H3 video VAE (posterior mean).
2. The paired upsampler enlarges the latent x2, x3 or x4 in space (`upsampler.py`).
3. The large latent is noised to sigma 0.5 with seeded noise, `x = (1 - sigma) up + sigma noise`, and denoised by two Euler
   steps on the patched Ref2VA transformer over sigmas linspace(sigma, 0, steps + 1).
4. Every call packs `[text | picture references | HD opening frame | the clip's sound | the generated video]`: the prompt
   and up to four pictures as Ref2VA presents them (`<Picture i>` labels, the release's 2048 short edge or the clip's area),
   their latents at t = 0.999 with the fixed keyframe noise, as Ref2VA's references (`graft_core.families.h3.ref2va`); the
   optional HD opening frame, encoded at the output canvas, as one more such frame at the rotary time of the clip's first
   latent frame (a read-only prefix, no picture number); the source sound through the H3 audio VAE as clean audio rows
   (t = 1, silence when the clip has none); the video rows at 1 - sigma.
5. Decode with the H3 video VAE (its spatial tiling), crop the padding off, centre-crop to `size`; the clip's sound is the
   output's sound.

Memory (a Graft choice; the release denoises the whole clip in each step): the whole clip when it fits the card, else
overlapping latent windows of 5k+2 frames on the VAE's 5-latent groups, each denoised with all steps and cross-faded over
the overlap (7 latent frames); the HD frame conditions the first window, the sound rows follow each window's time. A long
clip decodes in windows of latent groups too, cross-faded over the overlapping frames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F

from graft_core.packs import h3 as C
from graft_core.toolkit.images import cover_crop

SCALES = (2, 3, 4)
SIDE = 16  # the H3 video VAE's spatial factor: the clip is padded to it (to 32 where the scaled latent side would be odd)
GROUP = C.LATENTS_PER_CHUNK  # 5 latent frames per 17 pixel frames
OVERLAP = GROUP + 2  # latent frames two windows share (one group and the 2 tail latents of a 5k+2 window)
MIN_WINDOW = 2 * GROUP + 2  # 12 latent frames (39 pixel frames)


def to_24fps(frames: torch.Tensor, fps: float) -> torch.Tensor:
    """[F, H, W, C] at `fps` -> 24 fps, whole frames held to the next 24 fps slot (dropped or repeated)."""
    if fps <= 0:
        raise ValueError(f"the clip needs a positive frame rate, got {fps}")
    if abs(fps - C.FPS) < 1e-6:
        return frames
    n = frames.shape[0]
    out = max(1, math.floor(n * C.FPS / fps + 0.5))
    index = torch.clamp(torch.floor(torch.arange(out, dtype=torch.float64) * fps / C.FPS + 1e-9).long(), max=n - 1)
    return frames[index]


@dataclass(frozen=True)
class Grid:
    frames: int  # frames of the clip at 24 fps
    height: int
    width: int
    scale: int
    padded_frames: int  # 17n+5
    padded_height: int
    padded_width: int

    @property
    def latent(self) -> tuple[int, int, int]:
        return C.latent_frames(self.padded_frames), self.padded_height // SIDE, self.padded_width // SIDE

    @property
    def out_size(self) -> tuple[int, int]:
        """(height, width) of the upscaled clip before any centre crop."""
        return self.height * self.scale, self.width * self.scale


def grid(frames: int, height: int, width: int, scale: int) -> Grid:
    if scale not in SCALES:
        raise ValueError(f"TaoMate-RefVSR upscales x2, x3 or x4, got x{scale}")
    side = SIDE if scale % 2 == 0 else 2 * SIDE  # an odd scale keeps an odd latent side odd; the transformer needs it even
    ph, pw = -(-height // side) * side, -(-width // side) * side
    return Grid(frames, height, width, scale, C.align_frames(frames), ph, pw)


def pad_clip(frames: torch.Tensor, g: Grid) -> torch.Tensor:
    """[F, H, W, 3] float 0..1 -> [1, 3, F', H', W'] on the grid, edge-padded at the end, the bottom and the right."""
    x = frames[..., :3].permute(3, 0, 1, 2)[None].float()
    x = F.pad(x, (0, g.padded_width - g.width, 0, g.padded_height - g.height, 0, 0), mode="replicate")
    if g.padded_frames > g.frames:
        x = torch.cat([x, x[:, :, -1:].expand(-1, -1, g.padded_frames - g.frames, -1, -1)], dim=2)
    return x


def fit_picture(pixels: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """A picture [H, W, 3] cover-resized (bicubic, antialiased) and centre-cropped to height x width -> [H', W', 3]."""
    return cover_crop(pixels[..., :3].permute(2, 0, 1)[None].float(), width, height).clamp(0, 1)[0].permute(1, 2, 0)


def crop(video: torch.Tensor, g: Grid, size: tuple[int, int] | None) -> torch.Tensor:
    """[F', H', W', 3] decoded on the padded grid -> the clip's own frames and size, centre-cropped to `size` (h, w)."""
    h, w = g.out_size
    video = video[:g.frames, :h, :w]
    if size is None or size == (h, w):
        return video
    th, tw = size
    if th > h or tw > w:
        raise ValueError(f"the crop {tw}x{th} is larger than the upscaled clip {w}x{h}")
    top, left = (h - th) // 2, (w - tw) // 2
    return video[:, top:top + th, left:left + tw]


def parse_size(text: str) -> tuple[int, int] | None:
    """"" -> None, "2560x1440" -> (1440, 2560) (height, width)."""
    text = (text or "").strip().lower().replace(" ", "")
    if not text:
        return None
    try:
        w, h = (int(v) for v in text.split("x"))
    except ValueError:
        raise ValueError(f"size is WIDTHxHEIGHT, as 2560x1440, got {text!r}") from None
    if w <= 0 or h <= 0:
        raise ValueError(f"size is WIDTHxHEIGHT with positive sides, got {text!r}")
    return h, w


# -- windows -------------------------------------------------------------------------------------------------------------


def windows(frames: int, size: int) -> list[tuple[int, int]]:
    """Latent windows [start, end) of `size` (5k+2) frames over a 5n+2 latent, starts on 5-latent groups, `OVERLAP` shared."""
    if frames <= size:
        return [(0, frames)]
    if size < MIN_WINDOW or (size - 2) % GROUP:
        raise ValueError(f"a window is 5k+2 latent frames, at least {MIN_WINDOW}, got {size}")
    step = size - OVERLAP
    starts = list(range(0, frames - size, step)) + [frames - size]
    return [(s, s + size) for s in sorted(set(starts))]


def window_sizes(frames: int) -> list[int]:
    """Smaller and smaller window sizes to try (5k+2, from the whole clip down to `MIN_WINDOW`)."""
    out, size = [], frames
    while size > MIN_WINDOW:
        size = max(MIN_WINDOW, ((size - 2) // GROUP // 2) * GROUP + 2)
        out.append(size)
    return out


def ramp(n: int, start: int, end: int, before: int | None, after: int | None) -> torch.Tensor:
    """Weights [n] of a window [start, end) in a clip of n latent frames: 1 inside, rising over the overlap with the previous
    window (which ends at `before`) and falling over the next one's (which starts at `after`)."""
    w = torch.zeros(n, dtype=torch.float32)
    w[start:end] = 1.0
    if before is not None and before > start:
        k = before - start
        w[start:before] = torch.arange(1, k + 1, dtype=torch.float32) / (k + 1)
    if after is not None and after < end:
        k = end - after
        w[after:end] = torch.arange(k, 0, -1, dtype=torch.float32) / (k + 1)
    return w


def audio_span(start: int, end: int, total: int) -> tuple[int, int]:
    """The audio latents [a, b) of latent frames [start, end) (start on a group: 17 pixel frames per 5 latents)."""
    first = start // GROUP * C.FRAMES_PER_CHUNK
    frames = (end - start - 2) // GROUP * C.FRAMES_PER_CHUNK + C.LATENTS_PER_CHUNK
    a = int(round(first / C.FPS * C.AUDIO_LATENTS_PER_SECOND))
    b = a + C.audio_latents(frames)
    if b > total:
        a, b = max(0, total - (b - a)), total
    return a, b


def sigmas(sigma: float, steps: int) -> list[float]:
    return [float(s) for s in torch.linspace(float(sigma), 0.0, int(steps) + 1)]


def denoise(call: Callable[[torch.Tensor, torch.Tensor, float, bool], torch.Tensor], up: torch.Tensor, audio: torch.Tensor,
            noise: torch.Tensor, sigma: float, steps: int, size: int | None = None,
            on_step: Callable[[int, int], None] | None = None) -> torch.Tensor:
    """Euler from `up` noised to `sigma`, over the whole latent or windows of `size` latent frames cross-faded.
    `call(x, audio, sigma, hd)` is the velocity; `on_step(done, total)` reports progress."""
    frames = up.shape[2]
    spans = windows(frames, size or frames)
    grid_s = sigmas(sigma, steps)
    total, done = len(spans) * steps, 0
    out = torch.zeros_like(up, dtype=torch.float32)
    weight = torch.zeros(frames, dtype=torch.float32)
    for k, (start, end) in enumerate(spans):
        a0, a1 = audio_span(start, end, int(audio.shape[-1])) if len(spans) > 1 else (0, int(audio.shape[-1]))
        x = (1.0 - grid_s[0]) * up[:, :, start:end].float() + grid_s[0] * noise[:, :, start:end].float()
        for i in range(steps):
            v = call(x, audio[..., a0:a1], grid_s[i], k == 0)
            x = x + (grid_s[i + 1] - grid_s[i]) * v
            done += 1
            if on_step is not None:
                on_step(done, total)
        r = ramp(frames, start, end, spans[k - 1][1] if k else None, spans[k + 1][0] if k + 1 < len(spans) else None)
        out[:, :, start:end] += x * r[start:end].view(1, 1, -1, 1, 1)
        weight[start:end] += r[start:end]
    return out / weight.clamp(min=1e-8).view(1, 1, -1, 1, 1)


# -- decode in parts ---------------------------------------------------------------------------------------------------


def decode_parts(decode: Callable[[torch.Tensor], torch.Tensor], latent: torch.Tensor, groups: int) -> torch.Tensor:
    """[1, 24, 5n+2, h, w] -> pixels [F, H, W, 3] (CPU, float32), decoded `groups` latent groups at a time (+2 tail latents),
    one group shared between neighbours and cross-faded over its frames. `decode` maps a 5k+2 latent to [1, 3, 17k+5, H, W]."""
    frames = latent.shape[2]
    if (frames - 2) // GROUP <= groups:
        return decode(latent)[0].permute(1, 2, 3, 0).float().cpu()
    if groups < 2:
        raise ValueError(f"decoding in parts shares one latent group between neighbours: a part is at least 2 groups, got {groups}")
    n_groups = (frames - 2) // GROUP
    starts = list(range(0, n_groups - groups, groups - 1)) + [n_groups - groups]
    total = n_groups * C.FRAMES_PER_CHUNK + C.LATENTS_PER_CHUNK
    out, weight = None, torch.zeros(total)
    starts = sorted(set(starts))
    for k, g0 in enumerate(starts):
        lat = latent[:, :, g0 * GROUP:(g0 + groups) * GROUP + 2]
        pix = decode(lat)[0].permute(1, 2, 3, 0).float().cpu()  # [17 groups + 5, H, W, 3]
        f0 = g0 * C.FRAMES_PER_CHUNK
        f1 = f0 + pix.shape[0]
        before = (starts[k - 1] + groups) * C.FRAMES_PER_CHUNK + C.LATENTS_PER_CHUNK if k else None
        after = starts[k + 1] * C.FRAMES_PER_CHUNK if k + 1 < len(starts) else None
        r = ramp(total, f0, f1, before, after)[f0:f1]
        if out is None:
            out = torch.zeros(total, *pix.shape[1:], dtype=torch.float32)
        out[f0:f1] += pix * r.view(-1, 1, 1, 1)
        weight[f0:f1] += r
    return out / weight.clamp(min=1e-8).view(-1, 1, 1, 1)

