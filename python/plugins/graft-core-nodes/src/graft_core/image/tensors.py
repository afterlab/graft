"""Shared helpers of the image nodes: value checks, device placement and PIL conversion.

Images are `[B, H, W, 3]` float32 in 0..1 (sRGB, no premultiplied alpha), masks `[B, H, W]`.
"""

from __future__ import annotations

import graft as g
import numpy as np
import torch
from PIL import Image

MAX_SIDE = 16384


def rgb_of(value: g.ImageValue | torch.Tensor, name: str = "image") -> torch.Tensor:
    """The `[B, H, W, 3]` float tensor of an image input (a fourth channel is dropped)."""
    t = value.tensor if isinstance(value, g.ImageValue) else value
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if t.ndim != 4 or t.shape[-1] < 3:
        raise g.UserError(f"{name} must be an image of shape [batch, height, width, 3], got {tuple(t.shape)}")
    return t[..., :3].float()


def mask_of(value: g.MaskValue | torch.Tensor, name: str = "mask") -> torch.Tensor:
    """A mask as `[batch, height, width]` float32 (a single `[height, width]` becomes a batch of one); `name` goes into the error."""
    t = value.tensor if isinstance(value, g.MaskValue) else value
    if t.ndim == 2:
        t = t.unsqueeze(0)
    if t.ndim != 3:
        raise g.UserError(f"{name} must be a mask of shape [batch, height, width], got {tuple(t.shape)}")
    return t.float()


def check_side(width: int, height: int, what: str = "the result") -> None:
    """Refuse a picture with a side below 1 or above `MAX_SIDE`, before its memory is taken; `what` starts the message."""
    if width < 1 or height < 1:
        raise g.UserError(f"{what} would be {width}x{height}; both sides must be at least 1")
    if width > MAX_SIDE or height > MAX_SIDE:
        raise g.UserError(f"{what} would be {width}x{height}; a side may not exceed {MAX_SIDE} pixels")


def compute_device(ctx: g.Context) -> torch.device:
    """Where a node computes: the worker's accelerator, else the CPU."""
    return torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")


def broadcast_batch(a: torch.Tensor, b: torch.Tensor, what: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Give two batched tensors a common batch size; a batch of one repeats."""
    na, nb = a.shape[0], b.shape[0]
    if na == nb:
        return a, b
    if na == 1:
        return a.expand(nb, *a.shape[1:]), b
    if nb == 1:
        return a, b.expand(na, *b.shape[1:])
    raise g.UserError(f"{what}: batch sizes {na} and {nb} do not match (a batch of 1 repeats)")


def to_pil(frame: torch.Tensor) -> Image.Image:
    """One `[H, W, 3]` float frame as an 8-bit RGB image (rounded, clamped)."""
    arr = (frame.detach().float().clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()
    return Image.fromarray(arr, "RGB")


def to_pil_rgba(frame: torch.Tensor, alpha: torch.Tensor) -> Image.Image:
    """One `[H, W, 3]` frame and its `[H, W]` alpha (1 = opaque) as an 8-bit RGBA image."""
    rgb = to_pil(frame)
    rgb.putalpha(Image.fromarray((alpha.detach().float().clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy(), "L"))
    return rgb


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    """An RGB PIL image as a `[H, W, 3]` float32 tensor in 0..1."""
    if image.mode.startswith("I;16") or image.mode == "I":  # 16-bit grayscale: convert() would clip it to 8 bits
        gray = torch.from_numpy(np.asarray(image, dtype=np.float32).copy()).div_(65535.0).clamp_(0.0, 1.0)
        return gray.unsqueeze(-1).expand(-1, -1, 3).contiguous()
    return torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.uint8).copy()).float().div_(255.0)
