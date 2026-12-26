# Adapted from OzzyGT/flito_custom_blocks (Copyright 2026 The HuggingFace Team, Apache-2.0), occupancy_decoder_flito.py (its own reimplementation of TRELLIS's sparse-structure decoder, MIT); see SOURCE.md.
"""The occupancy decoder: a 16^3 sparse-structure latent to 64^3 occupancy logits (occupied where sigmoid(logit) >= the threshold).
It is TRELLIS's sparse-structure VAE decoder (microsoft/TRELLIS-image-large ss_dec_conv3d_16l8_fp16) as FLiTo uses it; layer norms over
the channels run in float32.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class OccupancyConfig:
    latent_channels: int = 8
    out_channels: int = 1
    block_out_channels: tuple[int, ...] = (512, 128, 32)
    layers_per_block: int = 2
    num_mid_blocks: int = 2

    def to_json(self) -> dict:
        return asdict(self)


class ChannelLayerNorm3d(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.layer_norm(x.permute(0, 2, 3, 4, 1).float(), self.normalized_shape, self.weight.float(), self.bias.float(), self.eps)
        return out.to(x.dtype).permute(0, 4, 1, 2, 3)


class ResBlock3d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm1 = ChannelLayerNorm3d(channels, eps=1e-5)
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm2 = ChannelLayerNorm3d(channels, eps=1e-5)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        return self.conv2(F.silu(self.norm2(h))) + x


class Upsample3d(nn.Module):
    """A convolution to 8x the channels, then a 2x 3-D pixel shuffle."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv3d(cin, cout * 8, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        b, c, d, h, w = x.shape
        x = x.reshape(b, c // 8, 2, 2, 2, d, h, w).permute(0, 1, 5, 2, 6, 3, 7, 4)
        return x.reshape(b, c // 8, d * 2, h * 2, w * 2)


class OccupancyDecoder(nn.Module):
    def __init__(self, cfg: OccupancyConfig):
        super().__init__()
        self.cfg = cfg
        ch = tuple(cfg.block_out_channels)
        self.conv_in = nn.Conv3d(cfg.latent_channels, ch[0], 3, padding=1)
        self.mid_blocks = nn.ModuleList([ResBlock3d(ch[0]) for _ in range(cfg.num_mid_blocks)])
        blocks: list[nn.Module] = []
        for i, c in enumerate(ch):
            blocks.extend(ResBlock3d(c) for _ in range(cfg.layers_per_block))
            if i < len(ch) - 1:
                blocks.append(Upsample3d(c, ch[i + 1]))
        self.blocks = nn.ModuleList(blocks)
        self.norm_out = ChannelLayerNorm3d(ch[-1], eps=1e-5)
        self.conv_out = nn.Conv3d(ch[-1], cfg.out_channels, 3, padding=1)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """`[B, 8, 16, 16, 16]` -> `[B, 1, 64, 64, 64]` logits, in the input's axis order."""
        h = self.conv_in(latent.to(self.conv_in.weight.dtype))
        for block in self.mid_blocks:
            h = block(h)
        for block in self.blocks:
            h = block(h)
        return self.conv_out(F.silu(self.norm_out(h)))
