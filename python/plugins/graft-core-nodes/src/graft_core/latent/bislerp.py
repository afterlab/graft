"""Bislerp: bilinear resize that interpolates the channel vector of each pixel on the sphere.

For every output pixel the four neighbouring latent vectors are combined with two spherical interpolations (along x,
then along y); the length of the result is the plain bilinear interpolation of the neighbours' lengths, so a constant
latent stays constant. Written from the formula. `[B, C, H, W]` and `[B, C, T, H, W]` tensors are accepted; the latter is
resized per frame (H and W only, T is kept).
"""

from __future__ import annotations

import torch

_EPS = 1e-6


def _taps(n_in: int, n_out: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Neighbour indices and the weight of the second neighbour, with half-pixel centres (align_corners=False)."""
    pos = ((torch.arange(n_out, device=device, dtype=torch.float64) + 0.5) * (n_in / n_out) - 0.5).clamp(0, n_in - 1)
    lo = pos.floor().long().clamp(max=n_in - 1)
    hi = (lo + 1).clamp(max=n_in - 1)
    return lo, hi, (pos - lo).float()


def slerp(a: torch.Tensor, b: torch.Tensor, t: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """Spherical interpolation of the vectors along `dim`; the length is interpolated linearly. `t` broadcasts."""
    na = a.norm(dim=dim, keepdim=True)
    nb = b.norm(dim=dim, keepdim=True)
    ua, ub = a / na.clamp_min(_EPS), b / nb.clamp_min(_EPS)
    cos = (ua * ub).sum(dim=dim, keepdim=True).clamp(-1.0, 1.0)
    omega = torch.acos(cos)
    sin = torch.sin(omega)
    near = sin.abs() < 1e-4  # parallel (or opposite): the sphere has no unique arc, fall back to a plain lerp
    safe = torch.where(near, torch.ones_like(sin), sin)
    wa = torch.where(near, 1 - t, torch.sin((1 - t) * omega) / safe)
    wb = torch.where(near, t + torch.zeros_like(wa), torch.sin(t * omega) / safe)
    return (wa * ua + wb * ub) * ((1 - t) * na + t * nb)


def _bislerp_2d(x: torch.Tensor, height: int, width: int) -> torch.Tensor:
    dtype = x.dtype
    x = x.float()
    xl, xh, xt = _taps(x.shape[-1], width, x.device)
    rows = slerp(x[..., xl], x[..., xh], xt.view(1, 1, 1, -1))
    yl, yh, yt = _taps(x.shape[-2], height, x.device)
    out = slerp(rows[..., yl, :], rows[..., yh, :], yt.view(1, 1, -1, 1))
    return out.to(dtype)


def bislerp(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Resize the last two dims of a 4-D or 5-D tensor to `size` = (height, width)."""
    height, width = int(size[0]), int(size[1])
    if x.ndim == 4:
        return _bislerp_2d(x, height, width)
    if x.ndim == 5:
        b, c, t, h, w = x.shape
        flat = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        out = _bislerp_2d(flat, height, width)
        return out.reshape(b, t, c, height, width).permute(0, 2, 1, 3, 4).contiguous()
    raise ValueError(f"bislerp takes a 4-D or 5-D tensor, got {x.ndim}-D")
