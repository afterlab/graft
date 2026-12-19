"""Stylise filters: AsciiArt, Dissolve, DodgeBurn and VHS. Torch only; noise comes from the seed, so a run repeats."""

from __future__ import annotations

from functools import lru_cache

import graft as g
import numpy as np
import torch
import torch.nn.functional as F
from graft import In, Out
from PIL import Image, ImageDraw, ImageFont

from graft_core.image.scale import resize_image, resize_mask
from graft_core.image.tensors import broadcast_batch, compute_device, mask_of, rgb_of

LUMA = (0.2126, 0.7152, 0.0722)
DEFAULT_RAMP = " .:-=+*#%@"
INK = {"white": (1.0, 1.0, 1.0), "green": (0.25, 1.0, 0.35), "amber": (1.0, 0.7, 0.15)}


def luma_of(x: torch.Tensor) -> torch.Tensor:
    return (x * torch.tensor(LUMA, device=x.device, dtype=x.dtype)).sum(-1)


# ---------------------------------------------------------------- ASCII

@lru_cache(maxsize=16)
def glyph_atlas(charset: str, cw: int, ch: int) -> torch.Tensor:
    """Coverage `[len(charset), ch, cw]` in 0..1 of each character drawn in a cw x ch cell."""
    try:
        font = ImageFont.load_default(size=max(6, int(ch * 0.9)))
    except TypeError:  # a Pillow build without FreeType ignores sizes
        font = ImageFont.load_default()
    tiles = []
    for c in charset:
        im = Image.new("L", (cw, ch), 0)
        if c.strip():
            ImageDraw.Draw(im).text((cw / 2, ch / 2), c, fill=255, font=font, anchor="mm")
        tiles.append(torch.from_numpy(np.asarray(im, dtype=np.float32).copy()) / 255.0)
    return torch.stack(tiles)


def ascii_art(x: torch.Tensor, cell: int, charset: str, color: str, invert: bool, contrast: float) -> torch.Tensor:
    """`x` `[B, H, W, 3]` -> the same size drawn in text. A cell is `cell` pixels wide and twice as tall."""
    charset = charset if len(charset) >= 2 else DEFAULT_RAMP
    b, h, w, _ = x.shape
    cw, chh = cell, cell * 2
    px, py = (-w) % cw, (-h) % chh
    nchw = x.permute(0, 3, 1, 2)
    if px or py:
        nchw = F.pad(nchw, (0, px, 0, py), mode="replicate")
    small = F.avg_pool2d(nchw, (chh, cw))  # [B, 3, gh, gw]
    lum = (small.permute(0, 2, 3, 1) * torch.tensor(LUMA, device=x.device)).sum(-1)
    lum = ((lum - 0.5) * contrast + 0.5).clamp(0.0, 1.0)
    if invert:
        lum = 1.0 - lum
    idx = (lum * (len(charset) - 1) + 0.5).long()
    atlas = glyph_atlas(charset, cw, chh).to(x.device)
    gh, gw = idx.shape[1:]
    cov = atlas[idx].permute(0, 1, 3, 2, 4).reshape(b, gh * chh, gw * cw)  # [B, H', W']
    if color == "source":
        ink = small.permute(0, 2, 3, 1)
        ink = ink / ink.amax(-1, keepdim=True).clamp_min(1e-3)  # keep hue, full brightness
        ink = ink.repeat_interleave(chh, 1).repeat_interleave(cw, 2)
    else:
        ink = torch.tensor(INK[color], device=x.device).expand(b, gh * chh, gw * cw, 3)
    return (cov.unsqueeze(-1) * ink)[:, :h, :w].clamp(0.0, 1.0)


@g.node(
    id="AsciiArt",
    version="1.0",
    title="ASCII art",
    category="image/effects",
    keywords=["ascii", "text art", "terminal", "characters", "matrix"],
    description="Redraw the image in text characters: each cell takes the character whose weight matches the cell's "
                "brightness, drawn in the cell's own colour (`source`) or in white, green or amber on black. The "
                "character ramp runs from dark to bright; the image keeps its size.",
    inputs=[
        In("image", "Image"),
        In("cell", "Int", default=8, min=3, max=64, description="Cell width in pixels (a cell is twice as tall)."),
        In("characters", "String", default=DEFAULT_RAMP, description="Characters from dark to bright (at least two)."),
        In("color", "String", default="source", choices=["source", *INK]),
        In("contrast", "Float", default=1.0, min=0.2, max=4.0, step=0.05, widget=g.w.slider()),
        In("invert", "Bool", default=False),
    ],
    outputs=[Out("image", "Image")],
    device="any",
)
def ascii_node(ctx: g.Context, *, image, cell, characters, color, contrast, invert) -> dict:
    out = ascii_art(rgb_of(image).to(compute_device(ctx)), cell, characters, color, invert, contrast)
    return {"image": g.ImageValue(out.cpu())}


# ---------------------------------------------------------------- Dissolve

def dissolve_mix(a: torch.Tensor, b: torch.Tensor, amount: float, grain: int, softness: float, seed: int) -> torch.Tensor:
    """Per-pixel random transition from `a` (amount 0) to `b` (amount 1); the threshold map is one per frame."""
    n, h, w, _ = a.shape
    gen = torch.Generator().manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    gh, gw = -(-h // grain), -(-w // grain)
    t = torch.rand(n, 1, gh, gw, generator=gen).to(a.device)
    t = F.interpolate(t, scale_factor=grain, mode="nearest")[:, 0, :h, :w]
    s = max(softness, 1e-4)
    m = ((amount * (1.0 + s) - t) / s).clamp(0.0, 1.0).unsqueeze(-1)
    return a + (b - a) * m


@g.node(
    id="Dissolve",
    version="1.0",
    title="Dissolve",
    category="image/effects",
    keywords=["dissolve", "noise transition", "crossfade", "random fade", "disintegrate"],
    description="Transition from the first image to the second through random pixels (or blocks of `grain` pixels): at "
                "amount 0 the result is the first image, at 1 the second. `softness` widens the fade of each pixel. A "
                "second image of another size is resized to the first.",
    inputs=[
        In("image", "Image"),
        In("other", "Image"),
        In("amount", "Float", default=0.5, min=0.0, max=1.0, step=0.01, widget=g.w.slider(), description="How far the transition is, 0 (first image) to 1 (second image)."),
        In("grain", "Int", default=1, min=1, max=64, description="Size of one dissolving block in pixels."),
        In("softness", "Float", default=0.0, min=0.0, max=1.0, step=0.01, widget=g.w.slider()),
        In("seed", "Seed", default=g.seed("fixed", 0), widget=g.w.seed()),
    ],
    outputs=[Out("image", "Image")],
    device="any",
)
def dissolve(ctx: g.Context, *, image, other, amount, grain, softness, seed) -> dict:
    device = compute_device(ctx)
    a, b = rgb_of(image).to(device), rgb_of(other, "other").to(device)
    if b.shape[1:3] != a.shape[1:3]:
        b = resize_image(b, a.shape[2], a.shape[1], "bicubic")
    a, b = broadcast_batch(a, b, "Dissolve")
    return {"image": g.ImageValue(dissolve_mix(a, b, amount, grain, softness, int(seed)).clamp(0.0, 1.0).cpu())}


# ---------------------------------------------------------------- Dodge and burn

RANGES = ("all", "shadows", "midtones", "highlights")


def tone_weight(lum: torch.Tensor, tone: str) -> torch.Tensor:
    if tone == "shadows":
        return (1.0 - lum) ** 2
    if tone == "highlights":
        return lum**2
    if tone == "midtones":
        return 4.0 * lum * (1.0 - lum)
    return torch.ones_like(lum)


def dodge_burn(x: torch.Tensor, mode: str, amount: float, tone: str, mask: torch.Tensor | None) -> torch.Tensor:
    """Dodge lightens (colour dodge, x / (1 - k)); burn darkens (colour burn, 1 - (1 - x) / (1 - k)); k = amount x
    tone weight x mask x 0.5, at most 0.9."""
    k = (0.5 * amount * tone_weight(luma_of(x), tone)).clamp(0.0, 0.9)
    if mask is not None:
        k = k * mask
    k = k.unsqueeze(-1)
    out = x / (1.0 - k) if mode == "dodge" else 1.0 - (1.0 - x) / (1.0 - k)
    return out.clamp(0.0, 1.0)


@g.node(
    id="DodgeBurn",
    version="1.0",
    title="Dodge and burn",
    category="image/adjust",
    keywords=["dodge", "burn", "lighten", "darken", "retouch", "exposure brush"],
    description="Lighten (dodge) or darken (burn) the image, optionally only where a mask is set and only in the shadows, "
                "midtones or highlights. Dodge is a colour dodge and burn a colour burn, so both keep hue and never clip "
                "abruptly; `amount` 1 is a strong move.",
    inputs=[
        In("image", "Image"),
        In("mask", "Mask", optional=True),
        In("mode", "String", default="dodge", choices=["dodge", "burn"]),
        In("amount", "Float", default=0.3, min=0.0, max=1.0, step=0.01, widget=g.w.slider(), description="How strong the move is, 0 to 1."),
        In("range", "String", default="midtones", choices=list(RANGES)),
    ],
    outputs=[Out("image", "Image")],
    device="any",
)
def dodge_burn_node(ctx: g.Context, *, image, mask, mode, amount, range) -> dict:  # noqa: A002
    device = compute_device(ctx)
    x = rgb_of(image).to(device)
    m = None
    if mask is not None:
        m = mask_of(mask).to(device)
        if m.shape[1:] != x.shape[1:3]:
            m = resize_mask(m, x.shape[2], x.shape[1])
        x, m = broadcast_batch(x, m.clamp(0.0, 1.0), "DodgeBurn")
    return {"image": g.ImageValue(dodge_burn(x.clamp(0.0, 1.0), mode, amount, range, m).cpu())}


# ---------------------------------------------------------------- VHS

_YIQ = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])


def _hblur(t: torch.Tensor, radius: int) -> torch.Tensor:
    """Box blur along the width of `[B, C, H, W]`."""
    if radius <= 0:
        return t
    k = 2 * radius + 1
    return F.avg_pool2d(F.pad(t, (radius, radius, 0, 0), mode="replicate"), (1, k), stride=1)


def _shift_rows(t: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Move each row of `[B, C, H, W]` right by `offsets` `[B, H]` pixels (linear, edges repeat)."""
    w = t.shape[-1]
    pos = torch.arange(w, device=t.device, dtype=t.dtype).view(1, 1, w) - offsets.unsqueeze(-1)
    pos = pos.clamp(0, w - 1)
    lo = pos.floor().long().clamp(max=w - 2) if w > 1 else pos.long()
    frac = (pos - lo).unsqueeze(1)
    idx = lo.unsqueeze(1).expand(-1, t.shape[1], -1, -1)
    if w == 1:
        return t
    a = torch.gather(t, 3, idx)
    b = torch.gather(t, 3, idx + 1)
    return a + (b - a) * frac


def vhs(x: torch.Tensor, *, bleed: int, chroma_shift: float, softness: int, jitter: float, tracking: float, scanlines: float,
        noise: float, dropouts: float, seed: int) -> torch.Tensor:
    """`x` `[B, H, W, 3]` 0..1 -> a worn-tape look. Each frame draws its own noise from `seed + frame`."""
    n, h, w, _ = x.shape
    m = _YIQ.to(x)
    yiq = (x @ m.T).permute(0, 3, 1, 2)  # [B, 3, H, W]
    y, iq = yiq[:, :1], yiq[:, 1:]
    y = _hblur(y, softness)
    iq = _hblur(iq, bleed)
    if chroma_shift:
        iq = _shift_rows(iq, torch.full((n, h), float(chroma_shift), device=x.device))
    yiq = torch.cat([y, iq], dim=1)
    out = []
    for i in range(n):
        gen = torch.Generator().manual_seed((int(seed) + i) & 0x7FFFFFFFFFFFFFFF)
        f = yiq[i : i + 1]
        rows = torch.arange(h, dtype=torch.float32)
        off = torch.zeros(h)
        if jitter > 0:  # slowly varying horizontal wobble plus a little per-row shake
            walk = F.avg_pool1d(torch.randn(1, 1, h, generator=gen), 9, stride=1, padding=4)[0, 0] * 3.0
            off += jitter * (walk + 0.3 * torch.randn(h, generator=gen))
        if tracking > 0:  # the bottom band of the frame is dragged sideways, hardest at the edge
            band = max(1, int(h * 0.08))
            ramp = ((rows - (h - band)) / band).clamp(0.0, 1.0)
            off += tracking * 40.0 * ramp**2 * (0.6 + 0.4 * torch.rand(h, generator=gen))
        f = _shift_rows(f, off.to(x.device).unsqueeze(0))
        rgb = (f.permute(0, 2, 3, 1) @ torch.linalg.inv(m).T)[0]
        if scanlines > 0:
            dark = (1.0 - torch.cos(torch.pi * rows)) / 2.0  # 0 on even rows, 1 on odd rows
            rgb = rgb * (1.0 - 0.5 * scanlines * dark).to(x.device).view(h, 1, 1)
        if noise > 0:
            rgb = rgb + (torch.randn(h, w, 1, generator=gen) * noise * 0.25).to(x.device)
        if dropouts > 0:  # bright streaks: a few rows get a short white run
            hit = torch.rand(h, generator=gen) < dropouts * 0.02
            for r in torch.nonzero(hit)[:, 0].tolist():
                start = int(torch.rand(1, generator=gen) * w)
                length = int(w * (0.05 + 0.25 * float(torch.rand(1, generator=gen))))
                rgb[r, start : start + length] = rgb[r, start : start + length] * 0.4 + 0.6
        out.append(rgb)
    return torch.stack(out).clamp(0.0, 1.0)


@g.node(
    id="VHS",
    version="1.0",
    title="VHS",
    category="image/effects",
    keywords=["vhs", "analog video", "tape", "retro", "scanlines", "crt", "glitch", "camcorder"],
    description="A worn video-tape look: colour bleeding and a small colour offset (chroma runs in YIQ), softened luma, "
                "wobbling lines, a dragged tracking band at the bottom, scanlines, noise and bright dropout streaks. "
                "Every frame of a batch draws its own noise from the seed. GLSL shader has a lighter VHS look.",
    inputs=[
        In("image", "Image"),
        In("bleed", "Int", default=6, min=0, max=40, description="Horizontal colour smear in pixels."),
        In("chroma_shift", "Float", default=3.0, min=-30.0, max=30.0, step=0.5, description="Colour offset in pixels."),
        In("softness", "Int", default=1, min=0, max=10, description="Horizontal luma blur in pixels."),
        In("jitter", "Float", default=0.4, min=0.0, max=5.0, step=0.05, widget=g.w.slider()),
        In("tracking", "Float", default=0.3, min=0.0, max=1.0, step=0.01, widget=g.w.slider()),
        In("scanlines", "Float", default=0.25, min=0.0, max=1.0, step=0.01, widget=g.w.slider()),
        In("noise", "Float", default=0.2, min=0.0, max=1.0, step=0.01, widget=g.w.slider()),
        In("dropouts", "Float", default=0.2, min=0.0, max=1.0, step=0.01, widget=g.w.slider()),
        In("seed", "Seed", default=g.seed("fixed", 0), widget=g.w.seed()),
    ],
    outputs=[Out("image", "Image")],
    device="any",
)
def vhs_node(ctx: g.Context, *, image, bleed, chroma_shift, softness, jitter, tracking, scanlines, noise, dropouts, seed) -> dict:
    x = rgb_of(image).to(compute_device(ctx)).clamp(0.0, 1.0)
    out = vhs(x, bleed=bleed, chroma_shift=chroma_shift, softness=softness, jitter=jitter, tracking=tracking,
              scanlines=scanlines, noise=noise, dropouts=dropouts, seed=int(seed))
    return {"image": g.ImageValue(out.cpu())}
