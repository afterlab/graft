"""Kandinsky 6.0 VSR tiled diffusion over a video, after diffusers' Kandinsky6SRPipeline (Apache-2.0): the KVAE latent of the
whole frame is cut into overlapping tiles, each enlarged by the latent upscaler to a size the transformer was trained on,
noised (variance preserving), refined in two pi-Flow evaluations, decoded and blended back with a Hann window.

Beyond the release: a clip of any length runs in windows of at most WINDOW frames (each padded to 1 + 4k frames by
repeating its last one), cross-faded over window_overlap frames; a frame of any size is padded (repeating its edges) to
whole latent pixels and at least one tile instead of being resized, and the result cut back. x2.25 pre-upscales the
pixels by exactly 1.125 (the release rounds that size to 16 px).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from graft_restore.kandinsky_vsr import config as C

PART_MARGIN = 64  # px of context around a part when the frame is encoded part by part


def tile_positions(length: int, tile: int, min_overlap: float, snap: int) -> list[int]:
    """Evenly spread starts (multiples of snap) of tiles covering 0..length with at least min_overlap of a tile shared."""
    if tile >= length:
        return [0]
    span = (length - tile) // snap
    stride = max(1, math.floor(tile * (1.0 - min_overlap) / snap))
    count = math.ceil(span / stride) + 1
    return [round(i * span / (count - 1)) * snap for i in range(count)]


def hann(h: int, w: int) -> torch.Tensor:
    """2-D Hann window without zero borders (a region one tile covers keeps a weight)."""
    return torch.hann_window(h + 2)[1:-1][:, None] * torch.hann_window(w + 2)[1:-1][None, :]


def pick_tile(h: int, w: int, tile: str = "auto", sizes: tuple[tuple[int, int], ...] = C.TILE_SIZES) -> tuple[int, int]:
    """The trained output tile (h, w) whose aspect is closest to the frame's, or the one asked ("512x768": width x height)."""
    if tile != "auto":
        tw, th = (int(x) for x in tile.split("x"))
        if (th, tw) not in sizes:
            raise ValueError(f"tile {tile} is not one the model was trained on")
        return th, tw
    return min(sizes, key=lambda hw: abs(hw[1] / hw[0] - w / h))


def windows(total: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Spans (start, end) of at most size frames over total, consecutive ones sharing overlap frames."""
    if total <= size:
        return [(0, total)]
    step = max(1, size - overlap)
    spans = [(s, min(s + size, total)) for s in range(0, total - overlap, step)]
    if spans[-1][1] < total:
        spans.append((total - size, total))
    return [s for i, s in enumerate(spans) if i == 0 or s[0] > spans[i - 1][0]]


def fade(spans: list[tuple[int, int]], i: int) -> torch.Tensor:
    """The weights of window i's frames: a ramp over the frames it shares with each neighbour."""
    a, b = spans[i]
    w = torch.ones(b - a)
    if i > 0 and (k := max(0, spans[i - 1][1] - a)):
        w[:k] = torch.arange(1, k + 1, dtype=torch.float32) / (k + 1)
    if i + 1 < len(spans) and (k := max(0, b - spans[i + 1][0])):
        w[-k:] = torch.minimum(w[-k:], torch.arange(k, 0, -1, dtype=torch.float32) / (k + 1))
    return w


@dataclass(frozen=True)
class Plan:
    """The geometry of one run: the frame after the pre-upscale (h, w), padded (ph, pw), the tile in and out, the tile starts."""

    scale: int
    pre: float
    h: int
    w: int
    ph: int
    pw: int
    tile_in: tuple[int, int]
    tile_out: tuple[int, int]
    tops: list[int]
    lefts: list[int]

    @property
    def tiles(self) -> list[tuple[int, int]]:
        return [(t, l) for t in self.tops for l in self.lefts]

    @property
    def out_size(self) -> tuple[int, int]:
        return self.h * self.scale, self.w * self.scale


def plan(h: int, w: int, scale: str, tile: str = "auto", overlap: float = C.OVERLAP,
         tile_sizes: tuple[tuple[int, int], ...] = C.TILE_SIZES) -> Plan:
    factor, pre = C.SCALES[scale]
    if pre != 1.0:
        h, w = round(h * pre), round(w * pre)
    th, tw = pick_tile(h, w, tile, tile_sizes)
    snap = C.SPATIAL
    if th % (snap * factor) or tw % (snap * factor):
        raise ValueError(f"the tile {tw}x{th} does not fall on the latent grid at x{factor}")
    tin = (th // factor, tw // factor)
    ph = max(tin[0], -(-h // snap) * snap)
    pw = max(tin[1], -(-w // snap) * snap)
    return Plan(factor, pre, h, w, ph, pw, tin, (th, tw), tile_positions(ph, tin[0], overlap, snap), tile_positions(pw, tin[1], overlap, snap))


def prepare(frames: torch.Tensor, p: Plan) -> torch.Tensor:
    """[F, H, W, 3] 0..1 -> [1, 3, F', ph, pw] in the KVAE's range (pixels / 128 - 1): pre-upscaled, padded at the bottom and
    right by repeating the edges, and in time to 1 + 4k frames by repeating the last one."""
    x = frames.permute(0, 3, 1, 2).float()
    if p.pre != 1.0:
        x = torch.cat([F.interpolate(c, size=(p.h, p.w), mode="bilinear", align_corners=False) for c in x.split(16)])
    x = F.pad(x, (0, p.pw - p.w, 0, p.ph - p.h), mode="replicate")
    n = x.shape[0]
    extra = (-(n - 1)) % C.TEMPORAL
    if extra:
        x = torch.cat([x, x[-1:].expand(extra, -1, -1, -1)])
    return (x * (255.0 / 128.0) - 1.0).permute(1, 0, 2, 3)[None]


def pixels(y: torch.Tensor) -> torch.Tensor:
    """A decoded [1, 3, F, H, W] tile in the KVAE's range -> [F, H, W, 3] 0..1 float32 (the release's ((y + 1) x 128 / 127.5 - 1))."""
    y = ((y[0].float() + 1) * (128 / 127.5) - 1).clamp(-1, 1)
    return ((y + 1) / 2).permute(1, 2, 3, 0)


def encode_tiles(video: torch.Tensor, p: Plan, encode: Callable[[torch.Tensor], torch.Tensor], whole: bool) -> list[torch.Tensor]:
    """The scaled latent of each tile ([1, 64, T, h/16, w/16]): cut from the whole frame's latent, or (whole False) each
    encoded from its part of the frame with PART_MARGIN px around it."""
    s = C.SPATIAL
    th, tw = p.tile_in
    if whole:
        z = encode(video)
        return [z[..., t // s:(t + th) // s, l // s:(l + tw) // s] for t, l in p.tiles]
    out = []
    for t, l in p.tiles:
        y0, x0 = max(0, t - PART_MARGIN), max(0, l - PART_MARGIN)
        y1, x1 = min(p.ph, t + th + PART_MARGIN), min(p.pw, l + tw + PART_MARGIN)
        z = encode(video[..., y0:y1, x0:x1])
        out.append(z[..., (t - y0) // s:(t - y0 + th) // s, (l - x0) // s:(l - x0 + tw) // s])
    return out


class Canvas:
    """The output of the whole clip, accumulated tile by tile and window by window; the weight is the same Hann sum in every
    window, so it factors into a spatial and a per-frame part."""

    def __init__(self, total: int, p: Plan):
        self.p = p
        oh, ow = p.ph * p.scale, p.pw * p.scale
        self.out = torch.zeros(total, oh, ow, 3)
        self.space = torch.zeros(oh, ow)
        win = hann(*p.tile_out)
        for t, l in p.tiles:
            self.space[t * p.scale:t * p.scale + p.tile_out[0], l * p.scale:l * p.scale + p.tile_out[1]] += win
        self.window = win
        self.time = torch.zeros(total)

    def add(self, start: int, weights: torch.Tensor, tile: tuple[int, int], frames: torch.Tensor) -> None:
        """frames [F', h, w, 3] of the tile at tile (input px) for the window from start with these frame weights."""
        n = weights.shape[0]
        y, x = tile[0] * self.p.scale, tile[1] * self.p.scale
        th, tw = self.p.tile_out
        w = self.window[None, :, :, None]
        for i in range(0, n, 16):
            j = min(n, i + 16)
            self.out[start + i:start + j, y:y + th, x:x + tw] += frames[i:j] * w * weights[i:j, None, None, None]

    def result(self) -> torch.Tensor:
        oh, ow = self.p.out_size
        out = self.out[:, :oh, :ow]
        out /= self.space[None, :oh, :ow, None]
        out /= self.time[:, None, None, None].clamp_min(1e-8)
        return out.clamp_(0, 1)


def run(frames: torch.Tensor, p: Plan, *, window: int, window_overlap: int, nfe: int,
        encode: Callable[[torch.Tensor], list[torch.Tensor]], upscale: Callable[[torch.Tensor, int], torch.Tensor],
        refine: Callable[[torch.Tensor, int, Callable[[], None]], torch.Tensor], decode: Callable[[torch.Tensor], torch.Tensor],
        check: Callable[[], None] = lambda: None, progress: Callable[[int, int], None] = lambda done, total: None) -> torch.Tensor:
    """[F, H, W, 3] 0..1 -> [F, sH, sW, 3] 0..1 float32 on the CPU. Per window, each network once over all tiles: encode (the
    tiles' latents of the prepared window), upscale each, refine each (index: its noise; it calls the tick it gets after
    each evaluation), decode each. progress counts the encode, and per tile the upscale, the evaluations and the decode."""
    total = frames.shape[0]
    spans = windows(total, window, window_overlap)
    tiles = p.tiles
    units = len(spans) * (1 + len(tiles) * (nfe + 2))
    done = 0

    def tick() -> None:
        nonlocal done
        done += 1
        progress(done, units)

    canvas = Canvas(total, p)
    for wi, (a, b) in enumerate(spans):
        check()
        latents = encode(prepare(frames[a:b], p))
        tick()
        lq = []
        for z in latents:
            check()
            lq.append(upscale(z, p.scale))
            tick()
        del latents
        refined = [refine(z, wi * len(tiles) + k, tick) for k, z in enumerate(lq)]
        del lq
        weights = fade(spans, wi)
        canvas.time[a:b] += weights
        for tile, z in zip(tiles, refined):
            check()
            canvas.add(a, weights, tile, pixels(decode(z)).cpu()[:b - a])
            tick()
    return canvas.result()
