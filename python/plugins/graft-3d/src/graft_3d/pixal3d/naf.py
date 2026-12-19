"""NAF, the guided feature upsampler Pixal3D applies to DINOv3 patch features (ported from valeoai/NAF `src/model/naf.py`,
`src/layers/{attentions,convolutions}.py`, Apache-2.0; see SOURCE.md).

An image encoder (a 1x1 and a 3x3 convolution stack, concatenated, average-pooled to the target size, with an axial 2-D
rotary embedding) gives a query per output pixel and, pooled again to the feature grid, a key per patch. Each output pixel
attends over the 9 x 9 patches around its own patch (the window is shifted inward at the borders, as NATTEN's dilated
neighbourhood attention does when the target is an integer multiple of the grid) and mixes their features.

Pixal3D only reads the upsampled map bilinearly at projected voxel centres, so `sample` evaluates the attention only at
the (at most four) output pixels around each point instead of building the whole map; the values are those of the full
map. No NATTEN dependency.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DIM, HEADS, KERNEL, ROPE_HEADS = 256, 4, 9, 4


class EncBlock(nn.Module):
    """GroupNorm-SiLU-conv twice (no residual, as NAF's encoder builds it)."""

    def __init__(self, channels: int, kernel: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel, padding=kernel // 2, padding_mode="reflect")
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel, padding=kernel // 2, padding_mode="reflect")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(F.silu(self.norm1(x)))
        return self.conv2(F.silu(self.norm2(x)))


def _encoder(hidden: int, kernel: int, layers: int = 2) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(3, hidden, kernel, padding=kernel // 2, padding_mode="reflect"),
                         *[EncBlock(hidden, kernel) for _ in range(layers)])


class AxialRoPE(nn.Module):
    """Rotary embedding over the pixel centres of an `H x W` map (each axis normalised to -1..1 separately). Per head of
    `D` channels, the first `D / 4` frequencies rotate by the row coordinate and the next `D / 4` by the column one; channel
    `i` pairs with channel `i + D / 2`. The periods are stored in the checkpoint."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.register_buffer("periods", torch.ones(dim // heads // 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        ys = (torch.arange(h, device=x.device, dtype=torch.float32) + 0.5) / h * 2 - 1
        xs = (torch.arange(w, device=x.device, dtype=torch.float32) + 0.5) / w * 2 - 1
        pos = torch.stack(torch.meshgrid(ys, xs, indexing="ij"), dim=-1).reshape(-1, 2)  # [HW, 2]
        angles = (2 * math.pi * pos[:, :, None] / self.periods.float()[None, None, :]).flatten(1).repeat(1, 2)  # [HW, D]
        t = x.float().reshape(b, self.heads, -1, h * w).transpose(2, 3)  # [B, n, HW, D]
        half = t.shape[-1] // 2
        rotated = torch.cat([-t[..., half:], t[..., :half]], dim=-1)
        t = t * angles.cos() + rotated * angles.sin()
        return t.transpose(2, 3).reshape(b, c, h, w).to(x.dtype)


class ImageEncoder(nn.Module):
    def __init__(self, dim: int = DIM):
        super().__init__()
        self.encoder = _encoder(dim // 2, 1)
        self.sem_encoder = _encoder(dim // 2, 3)
        self.rope = AxialRoPE(dim, ROPE_HEADS)

    def forward(self, image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        oh, ow = size
        if image.shape[-2] > 4 * oh or image.shape[-1] > 4 * ow:
            image = F.interpolate(image, size=(min(image.shape[-2], 4 * oh, 4 * ow), min(image.shape[-1], 4 * ow, 4 * oh)), mode="bilinear",
                                  align_corners=False)
        x = torch.cat([self.encoder(image), self.sem_encoder(image)], dim=1)
        return self.rope(F.adaptive_avg_pool2d(x, size))


class NAF(nn.Module):
    """`sample(image [1, 3, H, W] in 0..1, features [1, C, h, w], size, xy [N, 2])` -> `[N, C]`: the upsampled map of
    `size` (an integer multiple of `h, w`) read bilinearly at `xy` (grid_sample coordinates, border padding)."""

    def __init__(self, dim: int = DIM, heads: int = HEADS, kernel: int = KERNEL):
        super().__init__()
        self.image_encoder = ImageEncoder(dim)
        self.heads, self.kernel = heads, kernel

    def queries(self, image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        return self.image_encoder(image.to(next(self.parameters()).dtype), size)

    def attend(self, q_map: torch.Tensor, features: torch.Tensor, pixels: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
        """Upsampled features `[P, C]` at output pixels `pixels [P, 2]` (row, column)."""
        _, dq, hq, wq = q_map.shape
        _, c, h, w = features.shape
        if hq % h or wq % w:
            raise ValueError(f"NAF: the target {wq}x{hq} must be an integer multiple of the feature grid {w}x{h}")
        kh, kw = min(self.kernel, h), min(self.kernel, w)
        dy, dx = hq // h, wq // w
        n = self.heads
        keys = F.adaptive_avg_pool2d(q_map, (h, w))[0]  # [dq, h, w]
        k_win = keys.unfold(1, kh, 1).unfold(2, kw, 1)  # [dq, h-kh+1, w-kw+1, kh, kw]
        v_win = features[0].to(q_map.dtype).unfold(1, kh, 1).unfold(2, kw, 1)
        scale = (dq // n) ** -0.5
        out = torch.empty(pixels.shape[0], c, dtype=q_map.dtype, device=q_map.device)
        for s in range(0, pixels.shape[0], chunk):
            py, px = pixels[s : s + chunk, 0], pixels[s : s + chunk, 1]
            sy = (py // dy - kh // 2).clamp(0, h - kh)
            sx = (px // dx - kw // 2).clamp(0, w - kw)
            q = q_map[0][:, py, px].T.reshape(-1, n, dq // n)  # [p, n, dh]
            k = k_win[:, sy, sx].permute(1, 0, 2, 3).reshape(-1, n, dq // n, kh * kw)  # [p, n, dh, K]
            v = v_win[:, sy, sx].permute(1, 0, 2, 3).reshape(-1, n, c // n, kh * kw)  # [p, n, dv, K]
            attn = (torch.einsum("pnd,pndk->pnk", q, k) * scale).softmax(dim=-1)
            out[s : s + chunk] = torch.einsum("pnk,pndk->pnd", attn, v).reshape(-1, c)
        return out

    @torch.no_grad()
    def sample(self, image: torch.Tensor, features: torch.Tensor, size: tuple[int, int], xy: torch.Tensor) -> torch.Tensor:
        hq, wq = size
        q_map = self.queries(image, size)
        u = (((xy[:, 0].float() + 1) * wq - 1) / 2).clamp(0, wq - 1)
        v = (((xy[:, 1].float() + 1) * hq - 1) / 2).clamp(0, hq - 1)
        x0, y0 = u.floor().long(), v.floor().long()
        x1, y1 = (x0 + 1).clamp(max=wq - 1), (y0 + 1).clamp(max=hq - 1)
        fx, fy = (u - x0)[:, None], (v - y0)[:, None]
        corners = torch.stack([torch.stack([y0, x0], 1), torch.stack([y0, x1], 1), torch.stack([y1, x0], 1), torch.stack([y1, x1], 1)])
        flat = corners.reshape(-1, 2)
        ids = flat[:, 0] * wq + flat[:, 1]
        unique, inverse = torch.unique(ids, return_inverse=True)
        vals = self.attend(q_map, features, torch.stack([unique // wq, unique % wq], dim=1))[inverse].reshape(4, -1, features.shape[1]).float()
        return (vals[0] * (1 - fx) * (1 - fy) + vals[1] * fx * (1 - fy) + vals[2] * (1 - fx) * fy + vals[3] * fx * fy)

    def upsample(self, image: torch.Tensor, features: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """The whole upsampled map `[1, C, H, W]` (reference path for checks; `sample` is what the nodes use)."""
        hq, wq = size
        q_map = self.queries(image, size)
        yy, xx = torch.meshgrid(torch.arange(hq, device=q_map.device), torch.arange(wq, device=q_map.device), indexing="ij")
        out = self.attend(q_map, features, torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=1))
        return out.T.reshape(1, -1, hq, wq)
