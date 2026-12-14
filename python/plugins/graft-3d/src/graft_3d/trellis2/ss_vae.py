"""The sparse-structure decoder (ported from microsoft/TRELLIS `models/sparse_structure_vae.py`, MIT; see SOURCE.md):
3-D convolutions from the `[B, 8, 16, 16, 16]` latent to `[B, 1, 64, 64, 64]` occupancy logits (a cell is occupied where
the logit is positive). TRELLIS.2 reuses the decoder released with TRELLIS.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class DecoderConfig:
    latent_channels: int
    out_channels: int
    channels: tuple[int, ...]
    num_res_blocks: int
    num_res_blocks_middle: int

    def to_json(self) -> dict:
        return {**asdict(self), "channels": list(self.channels)}

    @classmethod
    def from_json(cls, raw: dict) -> "DecoderConfig":
        return cls(**{**raw, "channels": tuple(raw["channels"])})


class ChannelLayerNorm32(nn.LayerNorm):
    """LayerNorm over the channel axis of `[B, C, ...]`, in float32."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dim = x.dim()
        h = x.permute(0, *range(2, dim), 1).float()
        h = super().forward(h).to(x.dtype)
        return h.permute(0, dim - 1, *range(1, dim - 1)).contiguous()


def pixel_shuffle_3d(x: torch.Tensor, scale: int) -> torch.Tensor:
    b, c, h, w, d = x.shape
    c_ = c // scale**3
    x = x.reshape(b, c_, scale, scale, scale, h, w, d).permute(0, 1, 5, 2, 6, 3, 7, 4)
    return x.reshape(b, c_, h * scale, w * scale, d * scale)


class ResBlock3d(nn.Module):
    def __init__(self, channels: int, out_channels: int | None = None):
        super().__init__()
        out_channels = out_channels or channels
        self.norm1 = ChannelLayerNorm32(channels)
        self.norm2 = ChannelLayerNorm32(out_channels)
        self.conv1 = nn.Conv3d(channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.skip_connection = nn.Conv3d(channels, out_channels, 1) if channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip_connection(x)


class UpsampleBlock3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels * 8, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return pixel_shuffle_3d(self.conv(x), 2)


class SparseStructureDecoder(nn.Module):
    def __init__(self, cfg: DecoderConfig, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.cfg, self.dtype = cfg, dtype
        ch = cfg.channels
        self.input_layer = nn.Conv3d(cfg.latent_channels, ch[0], 3, padding=1)
        self.middle_block = nn.Sequential(*[ResBlock3d(ch[0]) for _ in range(cfg.num_res_blocks_middle)])
        blocks: list[nn.Module] = []
        for i, c in enumerate(ch):
            blocks += [ResBlock3d(c) for _ in range(cfg.num_res_blocks)]
            if i < len(ch) - 1:
                blocks.append(UpsampleBlock3d(c, ch[i + 1]))
        self.blocks = nn.ModuleList(blocks)
        self.out_layer = nn.Sequential(ChannelLayerNorm32(ch[-1]), nn.SiLU(), nn.Conv3d(ch[-1], cfg.out_channels, 3, padding=1))

    @property
    def upscale(self) -> int:
        return 2 ** (len(self.cfg.channels) - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layer(x.to(self.input_layer.weight.dtype)).to(self.dtype)
        h = self.middle_block(h)
        for block in self.blocks:
            h = block(h)
        h = h.to(x.dtype)
        return self.out_layer(h.to(self.out_layer[2].weight.dtype)).to(x.dtype)
