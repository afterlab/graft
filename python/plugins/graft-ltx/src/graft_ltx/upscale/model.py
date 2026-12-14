"""LTX-2.5 latent upsamplers: a small residual network that doubles a video latent in space (per frame) or in time.

Ported from diffusers (Apache-2.0) `latent_upscaler_ltx2.py`; see SOURCE.md. The key layout is the file's own.
The network works on raw VAE latents: normalised latents are denormalised with the VAE's statistics first and normalised again after.
"""

from __future__ import annotations

import math
from typing import Any

import graft as g
import torch
import torch.nn.functional as F
from torch import nn

RATIONAL = {0.75: (3, 4), 1.5: (3, 2), 2.0: (2, 1), 4.0: (4, 1)}


class ResBlock(nn.Module):
    def __init__(self, channels: int, dims: int = 3):
        super().__init__()
        conv = nn.Conv2d if dims == 2 else nn.Conv3d
        self.conv1 = conv(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(32, channels)
        self.conv2 = conv(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        return F.silu(self.norm2(self.conv2(h)) + x)


class PixelShuffle(nn.Module):
    def __init__(self, dims: int, factors: tuple[int, ...] = (2, 2, 2)):
        super().__init__()
        self.dims, self.factors = dims, factors

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.factors
        if self.dims == 3:
            return x.unflatten(1, (-1, *f[:3])).permute(0, 1, 5, 2, 6, 3, 7, 4).flatten(6, 7).flatten(4, 5).flatten(2, 3)
        if self.dims == 2:
            return x.unflatten(1, (-1, *f[:2])).permute(0, 1, 4, 2, 5, 3).flatten(4, 5).flatten(2, 3)
        return x.unflatten(1, (-1, *f[:1])).permute(0, 1, 3, 2, 4, 5).flatten(2, 3)


class BlurDown(nn.Module):
    def __init__(self, stride: int, kernel_size: int = 5):
        super().__init__()
        self.stride, self.k = stride, kernel_size
        k = torch.tensor([math.comb(kernel_size - 1, i) for i in range(kernel_size)])
        k2 = k[:, None] @ k[None, :]
        self.register_buffer("kernel", (k2 / k2.sum()).float()[None, None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 1:
            return x
        w = self.kernel.to(x.dtype).expand(x.shape[1], 1, self.k, self.k)
        return F.conv2d(x, w, stride=self.stride, padding=self.k // 2, groups=x.shape[1])


class RationalResampler(nn.Module):
    def __init__(self, channels: int, scale: float):
        super().__init__()
        if scale not in RATIONAL:
            raise g.Unsupported(f"latent upscaler scale {scale} is not supported; supported: {sorted(RATIONAL)}")
        self.num, self.den = RATIONAL[scale]
        self.conv = nn.Conv2d(channels, self.num**2 * channels, 3, padding=1)
        self.pixel_shuffle = PixelShuffle(2, (self.num, self.num))
        self.blur_down = BlurDown(self.den)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blur_down(self.pixel_shuffle(self.conv(x)))


class LatentUpsampler(nn.Module):
    def __init__(self, in_channels: int = 128, mid: int = 1024, blocks: int = 4, dims: int = 3, spatial: bool = True,
                 temporal: bool = False, rational: bool = False, scale: float = 2.0):
        super().__init__()
        self.dims, self.spatial, self.temporal = dims, spatial, temporal
        conv = nn.Conv2d if dims == 2 else nn.Conv3d
        self.initial_conv = conv(in_channels, mid, 3, padding=1)
        self.initial_norm = nn.GroupNorm(32, mid)
        self.res_blocks = nn.ModuleList([ResBlock(mid, dims) for _ in range(blocks)])
        if spatial and temporal:
            self.upsampler = nn.Sequential(nn.Conv3d(mid, 8 * mid, 3, padding=1), PixelShuffle(3))
        elif spatial:
            self.upsampler = RationalResampler(mid, scale) if rational else nn.Sequential(
                nn.Conv2d(mid, 4 * mid, 3, padding=1), PixelShuffle(2))
        elif temporal:
            self.upsampler = nn.Sequential(nn.Conv3d(mid, 2 * mid, 3, padding=1), PixelShuffle(1))
        else:
            raise g.Unsupported("a latent upsampler needs spatial or temporal upsampling")
        self.post_upsample_res_blocks = nn.ModuleList([ResBlock(mid, dims) for _ in range(blocks)])
        self.final_conv = conv(mid, in_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Raw latents `[B, C, F, H, W]` -> `[B, C, F, 2H, 2W]` (spatial) or `[B, C, 2F - 1, H, W]` (temporal)."""
        b = x.shape[0]
        x = F.silu(self.initial_norm(self.initial_conv(x)))
        for block in self.res_blocks:
            x = block(x)
        if self.temporal:
            x = self.upsampler(x)[:, :, 1:]
        else:
            x = x.permute(0, 2, 1, 3, 4).flatten(0, 1)
            x = self.upsampler(x).unflatten(0, (b, -1)).permute(0, 2, 1, 3, 4)
        for block in self.post_upsample_res_blocks:
            x = block(x)
        return self.final_conv(x)


def build(state: dict[str, torch.Tensor], config: dict[str, Any]) -> LatentUpsampler:
    """The network for a file: sizes from the tensor shapes, the mode from the config (else from the upsampler's shape)."""
    mid, cin = state["initial_conv.weight"].shape[:2]
    blocks = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("res_blocks."))
    rational = "upsampler.conv.weight" in state
    up = state["upsampler.conv.weight" if rational else "upsampler.0.weight"]
    cfg = config or {}
    temporal = cfg.get("temporal_upsample")
    spatial = cfg.get("spatial_upsample")
    if temporal is None or spatial is None:
        temporal = up.ndim == 5 and up.shape[0] == 2 * mid
        spatial = not temporal
    return LatentUpsampler(int(cin), int(mid), blocks, int(cfg.get("dims", 3)), bool(spatial), bool(temporal), rational,
                           float(cfg.get("spatial_scale", 2.0)))


def load(path: str, dtype: torch.dtype) -> LatentUpsampler:
    from graft_ltx.common import assign, read_state

    state, meta = read_state(path, prefix="")
    with torch.device("meta"):
        module = build(state, meta["config"])
    return assign(module, state, dtype, name=path.rsplit("/", 1)[-1], what="LTX-2.5 latent upscaler").eval().requires_grad_(False)


@torch.no_grad()
def upscale(module: LatentUpsampler, latent: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Normalised latents -> normalised latents, upscaled once."""
    dev = next(module.parameters()).device
    dt = next(module.parameters()).dtype
    m, s = mean.to(dev).view(1, -1, 1, 1, 1), std.to(dev).view(1, -1, 1, 1, 1)
    x = (latent.to(dev, torch.float32) * s + m).to(dt)
    return (module(x).float() - m) / s
