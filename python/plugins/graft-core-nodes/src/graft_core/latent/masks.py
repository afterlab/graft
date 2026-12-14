"""Masks over N-D latents: a mask in any of the shapes the nodes hand around, made broadcastable to a latent.

Latents are `[B, C, h, w]` (image), `[B, C, T, h, w]` (video) or `[B, C, L]` (audio); the result is `[B or 1, 1, *dims]`
float32. Image: the mask is reshaped to `[N, 1, H, W]` and resized bilinearly. Video: a 5-D `[N, 1, F, H, W]` mask is
resized over time and space (trilinear); a `[N, H, W]` or `[N, 1, H, W]` mask with N = 1 or the batch size is the same
mask on every latent frame, any other N is one mask per pixel frame, resampled over time to the latent frames. Audio: a
`[N, L]` or `[N, 1, L]` mask is resized linearly.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _bilinear(m: torch.Tensor, size: tuple[int, ...]) -> torch.Tensor:
    if tuple(m.shape[2:]) == tuple(size):
        return m
    mode = {1: "linear", 2: "bilinear", 3: "trilinear"}[len(size)]
    return F.interpolate(m, size=size, mode=mode, align_corners=False)


def mask_for(mask: torch.Tensor, shape: tuple[int, ...], device=None) -> torch.Tensor:
    """`mask` as `[B or 1, 1, *shape[2:]]` float32 on `device` for a latent of `shape` (module docstring)."""
    m = torch.as_tensor(mask).to(device, torch.float32) if device is not None else torch.as_tensor(mask).float()
    dims = tuple(int(n) for n in shape[2:])
    if len(dims) == 2:
        return _bilinear(m.reshape(-1, 1, *m.shape[-2:]), dims)
    if len(dims) == 1:
        return _bilinear(m.reshape(-1, 1, m.shape[-1]), dims)
    t, h, w = dims
    if m.ndim == 5:
        return _bilinear(m.reshape(m.shape[0], 1, *m.shape[-3:]), dims)
    m = m.reshape(-1, *m.shape[-2:])
    if m.shape[0] in (1, int(shape[0])):
        return _bilinear(m[:, None], (h, w))[:, :, None].expand(-1, -1, t, -1, -1)
    return _bilinear(m[None, None], (t, h, w))
