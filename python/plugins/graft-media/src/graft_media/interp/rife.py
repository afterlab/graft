"""RIFE frame interpolation network (IFNet, the v4.2x layout): a stack of coarse-to-fine flow blocks that predict
bidirectional flow, a blend mask and a feature map, with a small feature encoder in front.

Written from the published architecture description (Practical-RIFE, MIT); the widths, block depth and encoder
channels are read from the state dict, so the standard, heavy and lite files of the 4.25 and 4.26 releases
all build from one class. Input and output are RGB 0..1; any timestep in (0, 1) is accepted.
"""

from __future__ import annotations

import re

import torch
import torch.nn.functional as F
from torch import nn

SCALES = (16, 8, 4, 2, 1)
PAD_MULTIPLE = 64  # 16 (coarsest scale) x 4 (the block's two stride-2 convolutions)


def warp(image: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Backward warp `image` [B, C, H, W] by `flow` [B, 2, H, W] given in pixels (x, y); borders repeat."""
    _, _, h, w = flow.shape
    xs = torch.linspace(-1.0, 1.0, w, device=flow.device, dtype=flow.dtype).view(1, 1, 1, w).expand(flow.shape[0], 1, h, w)
    ys = torch.linspace(-1.0, 1.0, h, device=flow.device, dtype=flow.dtype).view(1, 1, h, 1).expand(flow.shape[0], 1, h, w)
    grid = torch.cat([xs, ys], 1)
    norm = torch.cat([flow[:, 0:1] / ((w - 1.0) / 2.0), flow[:, 1:2] / ((h - 1.0) / 2.0)], 1)
    return F.grid_sample(image, (grid + norm).permute(0, 2, 3, 1), mode="bilinear", padding_mode="border", align_corners=True)


class Head(nn.Module):
    """Feature encoder: 3 -> 16 channels at half size, then a transposed convolution back to full size."""

    def __init__(self, out_channels: int):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, out_channels, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.cnn0(x))
        x = self.relu(self.cnn1(x))
        x = self.relu(self.cnn2(x))
        return self.cnn3(x)


class ResConv(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, 1)
        self.beta = nn.Parameter(torch.ones(1, c, 1, 1))
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.conv(x) * self.beta + x)


class IFBlock(nn.Module):
    def __init__(self, in_planes: int, c: int, mid: int, depth: int):
        super().__init__()
        self.conv0 = nn.Sequential(
            nn.Sequential(nn.Conv2d(in_planes, mid, 3, 2, 1), nn.LeakyReLU(0.2, True)),
            nn.Sequential(nn.Conv2d(mid, c, 3, 2, 1), nn.LeakyReLU(0.2, True)),
        )
        self.convblock = nn.Sequential(*[ResConv(c) for _ in range(depth)])
        self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

    def forward(self, x: torch.Tensor, flow: torch.Tensor | None, scale: int):
        x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) / scale
            x = torch.cat((x, flow), 1)
        out = self.lastconv(self.convblock(self.conv0(x)))
        out = F.interpolate(out, scale_factor=scale, mode="bilinear", align_corners=False)
        return out[:, :4] * scale, out[:, 4:5], out[:, 5:]


class IFNet(nn.Module):
    def __init__(self, widths: list[tuple[int, int, int, int]], feat_channels: int):
        """`widths`: per block (input channels, first-conv channels, width, residual depth)."""
        super().__init__()
        self.blocks = nn.ModuleList([IFBlock(i, c, m, d) for i, m, c, d in widths])
        self.encode = Head(feat_channels)

    @classmethod
    def from_state_dict(cls, sd: dict[str, torch.Tensor]) -> "IFNet":
        count = 1 + max(int(m.group(1)) for k in sd if (m := re.match(r"blocks\.(\d+)\.", k)))
        if count != len(SCALES):
            raise ValueError(f"expected {len(SCALES)} flow blocks, found {count}")
        widths = []
        for b in range(count):
            depth = sum(1 for k in sd if re.fullmatch(rf"blocks\.{b}\.convblock\.\d+\.conv\.weight", k))
            first, second = sd[f"blocks.{b}.conv0.0.0.weight"], sd[f"blocks.{b}.conv0.1.0.weight"]
            widths.append((first.shape[1], first.shape[0], second.shape[0], depth))
        net = cls(widths, int(sd["encode.cnn3.weight"].shape[1]))
        net.load_state_dict(sd, strict=True)
        return net.eval()

    @torch.no_grad()
    def forward(self, img0: torch.Tensor, img1: torch.Tensor, timestep: float | torch.Tensor = 0.5) -> torch.Tensor:
        """The frame at `timestep` between img0 and img1 ([B, 3, H, W], sides a multiple of 64)."""
        b, _, h, w = img0.shape
        t = timestep if torch.is_tensor(timestep) else torch.full((b, 1, h, w), float(timestep), device=img0.device, dtype=img0.dtype)
        if t.ndim == 1:
            t = t.view(b, 1, 1, 1).expand(b, 1, h, w)
        f0, f1 = self.encode(img0), self.encode(img1)
        flow = mask = feat = None
        warped0, warped1 = img0, img1
        for block, scale in zip(self.blocks, SCALES):
            if flow is None:
                flow, mask, feat = block(torch.cat((img0, img1, f0, f1, t), 1), None, scale)
            else:
                wf0, wf1 = warp(f0, flow[:, :2]), warp(f1, flow[:, 2:4])
                delta, mask, feat = block(torch.cat((warped0, warped1, wf0, wf1, t, mask, feat), 1), flow, scale)
                flow = flow + delta
            warped0, warped1 = warp(img0, flow[:, :2]), warp(img1, flow[:, 2:4])
        m = torch.sigmoid(mask)
        return warped0 * m + warped1 * (1 - m)
