"""Small helpers for gate evidence: tensor hashes, image conversion and labelled grids."""

from __future__ import annotations

import hashlib

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def tensor_hash(t: torch.Tensor) -> str:
    """sha256 (first 16 hex digits) of the tensor's float32 bytes on the CPU."""
    data = t.detach().float().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(data).hexdigest()[:16]


def to_pil(image: torch.Tensor) -> Image.Image:
    """`[3, H, W]` in [0, 1] -> RGB image."""
    arr = (image.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def grid(
    cells: list[list[Image.Image]],
    row_labels: list[str],
    col_labels: list[str],
    *,
    cell: int = 384,
    label_width: int | None = None,
) -> Image.Image:
    """Rows x columns of thumbnails with labels on the left (`label_width` px wide) and on top."""
    font = ImageFont.load_default(size=max(14, cell // 18))
    left, top = label_width or cell // 2 + 40, 36
    rows, cols = len(cells), max(len(r) for r in cells)
    sheet = Image.new("RGB", (left + cols * cell, top + rows * cell), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    for c, label in enumerate(col_labels):
        draw.text((left + c * cell + 8, 8), label, fill=(230, 230, 230), font=font)
    for r, row in enumerate(cells):
        draw.text((8, top + r * cell + cell // 2 - 10), row_labels[r], fill=(230, 230, 230), font=font)
        for c, img in enumerate(row):
            thumb = img.copy()
            thumb.thumbnail((cell, cell))
            sheet.paste(thumb, (left + c * cell, top + r * cell))
    return sheet


def rms(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).pow(2).mean().sqrt())


def image_diff(a: Image.Image, b: Image.Image) -> tuple[float, float]:
    """Mean absolute difference (0-255) and PSNR in dB between two images of the same size."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    mse = float(((x - y) ** 2).mean())
    psnr = float("inf") if mse == 0 else 10.0 * np.log10(255.0**2 / mse)
    return float(np.abs(x - y).mean()), psnr
