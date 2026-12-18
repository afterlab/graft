"""LTX-2.5 audio VAE (stereo mel spectrogram <-> 8-channel latents, causal in time) in the original key layout.

Time is the `height` axis of the 2-D convolutions (`causality_axis: "height"`); the mel axis is the width. Latents are
`[B, 8, T, 16]` (4x in time and in mel bins); 25 latent frames per second of 16 kHz audio at mel hop 160.

Ported from diffusers (Apache-2.0) `autoencoder_kl_ltx2_audio.py`; see SOURCE.md.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

DOWNSAMPLE = 4
EPS = 1e-6


def pixel_norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).sum(1, keepdim=True, dtype=torch.float32) / x.shape[1] + EPS).to(x.dtype)


class CausalConv2d(nn.Module):
    """Pads the time axis (dim 2) on the past side only, the mel axis symmetrically."""

    def __init__(self, cin: int, cout: int, kernel: int = 3):
        super().__init__()
        pad = kernel - 1
        self.pad = (pad // 2, pad - pad // 2, pad, 0)
        self.conv = nn.Conv2d(cin, cout, kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, self.pad))


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = CausalConv2d(cin, cout)
        self.conv2 = CausalConv2d(cout, cout)
        if cin != cout:
            self.nin_shortcut = CausalConv2d(cin, cout, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(pixel_norm(x)))
        h = self.conv2(F.silu(pixel_norm(h)))
        return (self.nin_shortcut(x) if hasattr(self, "nin_shortcut") else x) + h


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (0, 1, 2, 0)))


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = CausalConv2d(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))[:, :, 1:]


class Stage(nn.Module):
    def __init__(self, cin: int, cout: int, blocks: int, sample: nn.Module | None, key: str):
        super().__init__()
        self.block = nn.ModuleList([ResBlock(cin if i == 0 else cout, cout) for i in range(blocks)])
        if sample is not None:
            setattr(self, key, sample)


class Mid(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block_1 = ResBlock(channels, channels)
        self.attn_1 = nn.Identity()
        self.block_2 = ResBlock(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block_2(self.attn_1(self.block_1(x)))


class Encoder(nn.Module):
    def __init__(self, ch: int, mult: tuple[int, ...], blocks: int, cin: int, z: int):
        super().__init__()
        self.conv_in = CausalConv2d(cin, ch)
        stages, c = [], ch
        for level, m in enumerate(mult):
            last = level == len(mult) - 1
            stages.append(Stage(c, ch * m, blocks, None if last else Downsample(ch * m), "downsample"))
            c = ch * m
        self.down = nn.ModuleList(stages)
        self.mid = Mid(c)
        self.conv_out = CausalConv2d(c, 2 * z)
        self.z = z

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """Log-mel `[B, 2, T, 64]` -> posterior mean `[B, 8, ~T/4, 16]`."""
        x = self.conv_in(mel)
        for stage in self.down:
            for block in stage.block:
                x = block(x)
            if hasattr(stage, "downsample"):
                x = stage.downsample(x)
        x = self.mid(x)
        return self.conv_out(F.silu(pixel_norm(x)))[:, : self.z]


class Decoder(nn.Module):
    def __init__(self, ch: int, mult: tuple[int, ...], blocks: int, out: int, z: int, mel_bins: int):
        super().__init__()
        top = ch * mult[-1]
        self.conv_in = CausalConv2d(z, top)
        self.mid = Mid(top)
        stages, c = [], top
        for level in reversed(range(len(mult))):
            stages.insert(0, Stage(c, ch * mult[level], blocks + 1, None if level == 0 else Upsample(ch * mult[level]), "upsample"))
            c = ch * mult[level]
        self.up = nn.ModuleList(stages)
        self.conv_out = CausalConv2d(c, out)
        self.out, self.mel_bins = out, mel_bins

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Latents `[B, 8, T, 16]` -> log-mel `[B, 2, 4T - 3, 64]`."""
        frames = max(z.shape[2] * DOWNSAMPLE - (DOWNSAMPLE - 1), 1)
        x = self.mid(self.conv_in(z))
        for level in reversed(range(len(self.up))):
            stage = self.up[level]
            for block in stage.block:
                x = block(x)
            if hasattr(stage, "upsample"):
                x = stage.upsample(x)
        x = self.conv_out(F.silu(pixel_norm(x)))[:, : self.out, :frames, : self.mel_bins]
        pad_t, pad_f = frames - x.shape[2], self.mel_bins - x.shape[3]
        return F.pad(x, (0, max(pad_f, 0), 0, max(pad_t, 0))) if pad_t > 0 or pad_f > 0 else x


class AudioAE(nn.Module):
    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        ch, mult = int(cfg["ch"]), tuple(cfg["ch_mult"])
        blocks, z = int(cfg["num_res_blocks"]), int(cfg["z_channels"])
        self.z_channels = z
        self.encoder = Encoder(ch, mult, blocks, int(cfg["in_channels"]), z)
        self.decoder = Decoder(ch, mult, blocks, int(cfg["out_ch"]), z, int(cfg["mel_bins"]))


def ddconfig(meta_config: dict[str, Any]) -> dict[str, Any]:
    """The file's `audio_vae.model.params.ddconfig`, else the LTX-2.5 values."""
    found = (((meta_config.get("audio_vae") or {}).get("model") or {}).get("params") or {}).get("ddconfig") or {}
    base = {"ch": 128, "ch_mult": [1, 2, 4], "num_res_blocks": 2, "z_channels": 8, "in_channels": 2, "out_ch": 2, "mel_bins": 64}
    base.update({k: v for k, v in found.items() if k in base})
    return base
