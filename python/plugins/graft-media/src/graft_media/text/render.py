"""Render text into an RGBA layer (straight alpha) and composite layers onto video frames."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageColor, ImageDraw, ImageFilter

import graft as g
from graft_media.edit.ops import from_float, require_frames, to_float, with_frames
from graft_media.text import fonts

ANCHORS = ["bottom-center", "top-center", "center", "top-left", "top-right", "bottom-left", "bottom-right", "center-left", "center-right"]
ALIGNS = ["center", "left", "right"]


def parse_color(value: str, default: str = "#ffffff") -> tuple[int, int, int, int]:
    text = (value or "").strip() or default
    try:
        r, gg, b, *a = ImageColor.getcolor(text, "RGBA")
    except ValueError as exc:
        raise g.UserError(f"{value!r} is not a colour (use a name or hex such as #ffcc00 or #000000aa)") from exc
    return r, gg, b, (a[0] if a else 255)


class Style:
    """Text look shared by every node here. size and stroke scale with the frame height so a style fits any resolution."""

    def __init__(self, *, font="Inter", fonts_folder="", size=5.0, color="#ffffff", stroke_color="#000000", stroke=8.0, shadow=True,
                 box_color="", box_padding=0.4, align="center", max_width=80.0, line_spacing=0.2):
        self.font, self.folder, self.size, self.color = font, fonts_folder or "", float(size), parse_color(color)
        self.stroke_color, self.stroke, self.shadow = parse_color(stroke_color, "#000000"), float(stroke), bool(shadow)
        self.box = parse_color(box_color) if (box_color or "").strip() else None
        self.padding, self.align, self.max_width, self.spacing = float(box_padding), align, float(max_width), float(line_spacing)

    def px(self, height: int) -> int:
        return max(6, round(self.size / 100.0 * height))


def wrap(text: str, font, limit: float) -> str:
    """Greedy word wrap to `limit` pixels; a word wider than the limit is broken between characters."""
    lines = []
    for raw in text.replace("\r", "").split("\n"):
        line = ""
        for word in raw.split(" "):
            trial = word if not line else line + " " + word
            if font.getlength(trial) <= limit:
                line = trial
                continue
            if line:
                lines.append(line)
            line = word
            while font.getlength(line) > limit and len(line) > 1:
                cut = len(line) - 1
                while cut > 1 and font.getlength(line[:cut]) > limit:
                    cut -= 1
                lines.append(line[:cut])
                line = line[cut:]
        lines.append(line)
    return "\n".join(lines)


def _over(rgb: np.ndarray, alpha: np.ndarray, color: tuple[int, int, int, int], mask: Image.Image) -> None:
    a = np.asarray(mask, dtype=np.float32) / 255.0 * (color[3] / 255.0)
    c = np.array(color[:3], dtype=np.float32) / 255.0
    out_a = a + alpha * (1 - a)
    safe = np.maximum(out_a, 1e-6)[..., None]
    rgb[:] = (c * a[..., None] + rgb * (alpha * (1 - a))[..., None]) / safe
    alpha[:] = out_a


def text_layer(text: str, style: Style, frame_h: int, frame_w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(rgb [h, w, 3], alpha [h, w]) float 0..1 for the text with its box, stroke and shadow, sized for a frame of frame_h x frame_w."""
    if not text.strip():
        raise g.UserError("the text is empty")
    px = style.px(frame_h)
    font = fonts.load(style.font, style.folder, px)
    body = wrap(text.strip("\n"), font, max(px, style.max_width / 100.0 * frame_w))
    sw = round(style.stroke / 100.0 * px)
    spacing = round(style.spacing * px)
    probe = ImageDraw.Draw(Image.new("L", (8, 8)))
    l, t, r, b = (round(v) for v in probe.multiline_textbbox((0, 0), body, font=font, spacing=spacing, align=style.align, stroke_width=sw))
    pad = round(style.padding * px) if style.box else 0
    shadow = round(px * 0.06) if style.shadow else 0
    blur = max(1, round(px * 0.05))
    margin = pad + sw + shadow + 2 * blur
    w, h = r - l + 2 * margin, b - t + 2 * margin
    origin = (margin - l, margin - t)
    rgb, alpha = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)

    def mask(stroke_width: int, offset=(0, 0)) -> Image.Image:
        m = Image.new("L", (w, h), 0)
        ImageDraw.Draw(m).multiline_text((origin[0] + offset[0], origin[1] + offset[1]), body, font=font, fill=255, spacing=spacing,
                                         align=style.align, stroke_width=stroke_width)
        return m

    if style.box:
        box = Image.new("L", (w, h), 0)
        ImageDraw.Draw(box).rounded_rectangle((margin - pad, margin - pad, w - margin + pad - 1, h - margin + pad - 1),
                                              radius=round(pad * 0.6), fill=255)
        _over(rgb, alpha, style.box, box)
    if shadow:
        _over(rgb, alpha, (0, 0, 0, 160), mask(sw, (shadow, shadow)).filter(ImageFilter.GaussianBlur(blur)))
    if sw > 0:
        _over(rgb, alpha, style.stroke_color, mask(sw))
    _over(rgb, alpha, style.color, mask(0))
    return torch.from_numpy(rgb), torch.from_numpy(alpha)


def _paste(rgb: np.ndarray, alpha: np.ndarray, src_rgb: np.ndarray, src_a: np.ndarray, x: int, y: int) -> None:
    h, w = src_a.shape
    d_rgb, d_a = rgb[y:y + h, x:x + w], alpha[y:y + h, x:x + w]
    out_a = src_a + d_a * (1 - src_a)
    safe = np.maximum(out_a, 1e-6)[..., None]
    rgb[y:y + h, x:x + w] = (src_rgb * src_a[..., None] + d_rgb * (d_a * (1 - src_a))[..., None]) / safe
    alpha[y:y + h, x:x + w] = out_a


def lower_third(lines: list[tuple[torch.Tensor, torch.Tensor]], *, panel: tuple[int, int, int, int] | None, bar: tuple[int, int, int, int],
                bar_w: int, pad: int, gap: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack text layers left-aligned inside a translucent panel with an accent bar on its left edge."""
    w = max(a.shape[1] for _, a in lines) + 2 * pad + bar_w
    h = sum(a.shape[0] for _, a in lines) + gap * (len(lines) - 1) + 2 * pad
    rgb, alpha = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    if panel is not None:
        _over(rgb, alpha, panel, Image.new("L", (w, h), 255))
    _over(rgb, alpha, bar, Image.fromarray(np.pad(np.full((h, bar_w), 255, np.uint8), ((0, 0), (0, w - bar_w)))))
    y = pad
    for layer_rgb, layer_a in lines:
        _paste(rgb, alpha, layer_rgb.numpy(), layer_a.numpy(), bar_w + pad, y)
        y += layer_a.shape[0] + gap
    return torch.from_numpy(rgb), torch.from_numpy(alpha)


def place(anchor: str, layer_w: int, layer_h: int, frame_w: int, frame_h: int, margin_pct: float) -> tuple[int, int]:
    """Top-left corner of a layer for an anchor; the margin is a percentage of the frame height."""
    m = round(margin_pct / 100.0 * frame_h)
    if anchor == "center":
        v, h = "center", "center"
    else:
        v, h = anchor.split("-")
    x = {"left": m, "right": frame_w - layer_w - m}.get(h, (frame_w - layer_w) // 2)
    y = {"top": m, "bottom": frame_h - layer_h - m}.get(v, (frame_h - layer_h) // 2)
    return x, y


def composite(video: g.VideoValue, jobs: list[dict]) -> g.VideoValue:
    """Draw layers onto the frames. Each job: rgb, alpha (the layer), x, y (int or a list per frame), first, last (frame range, last
    exclusive), gain (float or per-frame list of opacity multipliers, indexed from first). Frames are changed on a copy."""
    frames = require_frames(video)
    n, H, W, _ = frames.shape
    out = frames.clone()
    for job in jobs:
        rgb, alpha = job["rgb"], job["alpha"]
        lh, lw = alpha.shape
        first, last = max(0, job["first"]), min(n, job["last"])
        for f in range(first, last):
            i = f - job["first"]
            gain = job["gain"][i] if isinstance(job["gain"], list) else job["gain"]
            x = job["x"][i] if isinstance(job["x"], list) else job["x"]
            y = job["y"][i] if isinstance(job["y"], list) else job["y"]
            x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + lw), min(H, y + lh)
            if gain <= 0 or x1 <= x0 or y1 <= y0:
                continue
            sx, sy = x0 - x, y0 - y
            a = (alpha[sy:sy + y1 - y0, sx:sx + x1 - x0] * gain).unsqueeze(-1)
            src = rgb[sy:sy + y1 - y0, sx:sx + x1 - x0]
            dst = to_float(out[f, y0:y1, x0:x1, :3])
            out[f, y0:y1, x0:x1, :3] = from_float(src * a + dst * (1 - a), out.dtype)
    return with_frames(video, out)


def ramp(f: int, first: int, last: int, fade_in: int, fade_out: int) -> float:
    """Opacity at frame f of a clip shown over [first, last): linear fades at both ends."""
    g_in = 1.0 if fade_in <= 0 else min(1.0, (f - first + 1) / (fade_in + 1))
    g_out = 1.0 if fade_out <= 0 else min(1.0, (last - f) / (fade_out + 1))
    return max(0.0, min(g_in, g_out))
