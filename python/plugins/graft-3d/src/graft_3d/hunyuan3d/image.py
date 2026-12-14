"""The image prompt of Hunyuan3D 2.1: the object centred on white with a border, then DINOv2 tokens.

The object (alpha > 0.5) is cropped to its bounding box, scaled so its longer side fills 1 - border_ratio of a square
canvas, composited on white and resized to the encoder's input size; pixels are normalised with the ImageNet mean and
std. The conditioning is every token of the last layer after the final layer norm (class token first); the negative
prompt of classifier-free guidance is all zeros.
"""

from __future__ import annotations

import graft as g
import numpy as np
import torch
import torch.nn as nn

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def prepare(image: torch.Tensor, alpha: torch.Tensor | None, size: int, border_ratio: float = 0.15) -> torch.Tensor:
    """`[1, 3, size, size]` normalised pixels of one `[H, W, 3]` image (0..1) with an optional `[H, W]` alpha (1 = object)."""
    from PIL import Image

    rgb = image.clamp(0, 1).float().cpu().numpy()
    h, w = rgb.shape[:2]
    a = np.ones((h, w), np.float32) if alpha is None else alpha.clamp(0, 1).float().cpu().numpy()
    ys, xs = np.nonzero(a > 0.5)
    if xs.size == 0:
        raise g.UserError("the mask leaves nothing of the object (no pixel above 0.5); check mask_is or remove the background first")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgb, a = rgb[y0:y1, x0:x1], a[y0:y1, x0:x1]
    comp = rgb * a[..., None] + (1 - a[..., None])
    oh, ow = comp.shape[:2]
    inner = max(1, round(size * (1 - border_ratio)))
    s = inner / max(oh, ow)
    nh, nw = max(1, round(oh * s)), max(1, round(ow * s))
    obj = Image.fromarray((comp * 255 + 0.5).astype(np.uint8), "RGB").resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(obj, ((size - nw) // 2, (size - nh) // 2))
    x = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255).permute(2, 0, 1)[None]
    return (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)


@torch.no_grad()
def features(model: nn.Module, pixels: torch.Tensor) -> torch.Tensor:
    """`[B, L, C]` float32 last hidden states (after the final layer norm) of normalised `pixels`."""
    p = next(model.parameters())
    return model(pixel_values=pixels.to(p.device, p.dtype)).last_hidden_state.float()
