"""The MAGREF reference canvas (MAGREF-Video/MAGREF `magref/subject2video.py` `process_refimg` and `resize_and_pad`,
Apache-2.0): a white canvas at the video size split into 1, 2, 3, 4, 6 or 8 blocks (the smallest layout that holds the
pictures), each picture scaled to fit its block (aspect kept, Lanczos) and centred on white, and the region mask of the
pictures. The reference shuffles the pictures and the blocks at random; here the order is the order given (row by row),
so a graph gives the same canvas every run.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from graft_core.image.scale import resize_image

SCALES = (1, 2, 3, 4, 6, 8)
MAX_PICTURES = SCALES[-1]
WHITE = 1.0


def layout(count: int, width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Blocks `(x0, y0, x1, y1)` of the smallest layout with at least `count` blocks (the reference's block_layout)."""
    if count < 1:
        raise ValueError("at least one picture")
    scale = min((s for s in SCALES if s >= count), default=MAX_PICTURES)
    cols, rows = {1: (1, 1), 2: (2, 1), 3: (3, 1), 4: (2, 2), 6: (3, 2), 8: (4, 2)}[scale]
    bw, bh = width // cols, height // rows
    blocks = []
    for r in range(rows):
        for c in range(cols):
            x1 = width if c == cols - 1 else bw * (c + 1)
            y1 = height if r == rows - 1 else bh * (r + 1)
            blocks.append((bw * c, bh * r, x1, y1))
    return blocks


def flatten(picture: torch.Tensor) -> torch.Tensor:
    """`[H, W, C]` in 0..1 as RGB: an alpha channel is composited over white (the reference's RGBA handling)."""
    rgb = picture[..., :3].float()
    if picture.shape[-1] == 4:
        a = picture[..., 3:4].float()
        rgb = rgb * a + WHITE * (1.0 - a)
    return rgb.clamp(0.0, 1.0)


# Stays: Lanczos with sizes cut by int() (the reference's), not the antialiased bicubic / bilinear of `cover_crop`.
def fit_pad(picture: torch.Tensor, width: int, height: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`picture` `[H, W, 3]` scaled to fit `width` x `height` with its aspect kept (Lanczos) and centred on white:
    the padded picture `[height, width, 3]` and its mask `[height, width]` (1 on the picture)."""
    h, w = picture.shape[:2]
    if w / h > width / height:
        nw, nh = width, int(width / (w / h))
    else:
        nh, nw = height, int(height * (w / h))
    nw, nh = max(1, nw), max(1, nh)
    scaled = resize_image(picture[None], nw, nh, "lanczos")[0]
    left, top = (width - nw) // 2, (height - nh) // 2
    out = torch.full((height, width, 3), WHITE)
    out[top:top + nh, left:left + nw] = scaled
    mask = torch.zeros(height, width)
    mask[top:top + nh, left:left + nw] = 1.0
    return out, mask


def canvas(pictures: list[torch.Tensor], width: int, height: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The reference canvas `[height, width, 3]` and its region mask `[height, width]` for up to eight pictures."""
    if len(pictures) > MAX_PICTURES:
        raise ValueError(f"MAGREF lays out at most {MAX_PICTURES} pictures, got {len(pictures)}")
    out = torch.full((height, width, 3), WHITE)
    mask = torch.zeros(height, width)
    for picture, (x0, y0, x1, y1) in zip(pictures, layout(len(pictures), width, height)):
        img, m = fit_pad(flatten(picture), x1 - x0, y1 - y0)
        out[y0:y1, x0:x1] = img
        mask[y0:y1, x0:x1] = m
    return out, mask


def latent_mask(mask: torch.Tensor, stride: int = 8) -> torch.Tensor:
    """The region mask on the latent grid `[h // stride, w // stride]`: 1 where any pixel of the cell is a picture."""
    h, w = mask.shape
    m = mask[: h // stride * stride, : w // stride * stride][None, None]
    return F.max_pool2d(m, stride)[0, 0]
