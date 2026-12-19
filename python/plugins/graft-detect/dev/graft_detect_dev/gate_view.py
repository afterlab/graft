"""Dev tooling: overlays that make masks and boxes visible in evidence images."""

from __future__ import annotations

import torch
from PIL import Image, ImageDraw
from graft_core.toolkit.images import to_pil

PALETTE = [(255, 64, 64), (64, 200, 255), (255, 210, 64), (120, 255, 120), (230, 120, 255), (255, 150, 60)]


def overlay(frame: torch.Tensor, masks: torch.Tensor, boxes: torch.Tensor | None = None, labels: list[str] | None = None) -> Image.Image:
    """`frame` `[H, W, 3]`; every mask of `[N, H, W]` tinted in its own colour, boxes outlined and labelled."""
    base = frame.clone()
    for i, m in enumerate(masks):
        colour = torch.tensor(PALETTE[i % len(PALETTE)], dtype=torch.float32) / 255.0
        a = (m.float().clamp(0, 1) * 0.5).unsqueeze(-1)
        base = base * (1 - a) + colour * a
    img = to_pil(base)
    if boxes is not None:
        d = ImageDraw.Draw(img)
        for i, b in enumerate(boxes.tolist()):
            colour = PALETTE[i % len(PALETTE)]
            d.rectangle(b, outline=colour, width=3)
            if labels:
                d.text((b[0] + 4, max(0, b[1] - 14)), labels[i], fill=colour)
    return img


def grid(cells: list[Image.Image], labels: list[str], *, columns: int, width: int = 600) -> Image.Image:
    """A labelled contact sheet; every cell is scaled to `width` and the rows take the height of their tallest cell."""
    fitted = []
    for img in cells:
        s = width / img.width
        fitted.append(img.resize((width, max(1, round(img.height * s))), Image.Resampling.LANCZOS))
    rows = [fitted[i : i + columns] for i in range(0, len(fitted), columns)]
    heights = [max(c.height for c in row) + 20 for row in rows]
    out = Image.new("RGB", (columns * width, sum(heights)), (24, 24, 24))
    draw = ImageDraw.Draw(out)
    y = 0
    for r, row in enumerate(rows):
        for c, img in enumerate(row):
            out.paste(img, (c * width, y + 20))
            draw.text((c * width + 6, y + 4), labels[r * columns + c], fill=(235, 235, 235))
        y += heights[r]
    return out


def mask_image(mask: torch.Tensor) -> Image.Image:
    """`[H, W]` mask as a grey image."""
    return to_pil(mask.float().clamp(0, 1)[..., None].expand(-1, -1, 3))
