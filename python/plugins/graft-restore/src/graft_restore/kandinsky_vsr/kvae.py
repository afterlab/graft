"""The Kandinsky 6 video KVAE (16x in space, 4x in time, 64 channels), causal: every convolution pads time with the frames the
segment before it left in a cache, so a video encoded or decoded 16 frames at a time equals one pass over it.

After diffusers' autoencoder_kandinsky6_sr.py (Apache-2.0); see SOURCE.md.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_restore.kandinsky_vsr.config import KVAEConfig

SEGMENT_FRAMES = 16  # the release's pixel frames per causal segment; any multiple of 4 gives the same result, fewer use less memory
ENCODE_FRAMES = 8  # Graft's: the encoder sees the whole frame
DECODE_FRAMES = 4  # Graft's: a 512 x 768 tile at 16 frames holds 256-channel maps of the full tile, over 3 GB each
CONV_CHUNK_ELEMENTS = 2 * 10**9  # a convolution input with more elements runs in chunks of time


class SafeConv3d(nn.Conv3d):
    """Conv3d that convolves a very large input chunk by chunk along time, each chunk led by the last kernel - 1 frames of
    the one before (the same result as one call)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() <= CONV_CHUNK_ELEMENTS:
            return super().forward(x)
        k = self.kernel_size[0]
        chunks = torch.chunk(x, math.ceil(x.numel() / CONV_CHUNK_ELEMENTS), dim=2)
        if k > 1 and any(c.size(2) < k for c in chunks):
            if chunks[0].numel() * (k / chunks[0].size(2)) >= CONV_CHUNK_ELEMENTS:
                raise ValueError("the frames are too large for one 3-D convolution")
            return torch.cat([super(SafeConv3d, self).forward(x[:, :, i:i + k]) for i in range(0, x.size(2) - k + 1, self.stride[0])], dim=2)
        out = []
        for i, chunk in enumerate(chunks):
            carried = chunk if i == 0 or k == 1 else torch.cat([carried[:, :, -k + 1:], chunk], dim=2)
            out.append(super().forward(carried))
        return torch.cat(out, dim=2)


class CausalConv3d(nn.Module):
    """Causal 3-D convolution: zero padding in space; in time the first segment repeats its first frame kernel - 1 times and
    later ones take the frames the segment before left in cache["padding"] (mutated in place)."""

    def __init__(self, cin: int, cout: int, kernel: int | tuple[int, int, int], stride: tuple[int, int, int] = (1, 1, 1)):
        super().__init__()
        kt, kh, kw = kernel if isinstance(kernel, tuple) else (kernel,) * 3
        self.hpad, self.wpad, self.tpad, self.kt, self.st = kh // 2, kw // 2, kt - 1, kt, stride[0]
        self.conv = SafeConv3d(cin, cout, (kt, kh, kw), stride=stride)

    @staticmethod
    def make_cache() -> dict:
        return {"padding": None}

    def forward(self, x: torch.Tensor, cache: dict) -> torch.Tensor:
        b, _, n, h, w = x.shape
        x = F.pad(x, (self.wpad, self.wpad, self.hpad, self.hpad))
        padding = x[:, :, :1].expand(-1, -1, self.tpad, -1, -1) if cache["padding"] is None else cache["padding"]
        s = self.st
        frames = (n + 1) // 2 if s == 2 else n
        out = torch.empty((b, self.conv.out_channels, frames, h, w), dtype=x.dtype, device=x.device)
        off_out = math.ceil(padding.size(2) / s)
        off_in = off_out * s - padding.size(2)
        if off_out > 0:
            out[:, :, :off_out] = self.conv(torch.cat([padding, x[:, :, :off_in + self.kt - s]], dim=2))
        if off_out < frames:
            out[:, :, off_out:] = self.conv(x[:, :, off_in:])
        keep = off_in + s * math.trunc((n - off_in - self.kt) / s) + s
        cache["padding"] = torch.cat([padding[:, :, keep:], x], dim=2) if keep < 0 else x[:, :, keep:].clone()
        return out


class RMSNorm(nn.Module):
    """RMS norm over the channels of [B, C, T, H, W], in float32."""

    def __init__(self, channels: int):
        super().__init__()
        self.scale = channels ** 0.5
        self.gamma = nn.Parameter(torch.ones(channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x.float(), dim=1).to(x.dtype) * self.scale * self.gamma


class SpatialNorm(nn.Module):
    """RMS norm scaled and shifted by 1x1 convolutions of the latent zq, nearest-upsampled to the features; in the first
    segment the first latent frame is upsampled on its own (T + 1 latent frames make 4T + 1 pixel frames)."""

    def __init__(self, channels: int, zq_channels: int):
        super().__init__()
        self.norm_layer = RMSNorm(channels)
        self.conv_y = SafeConv3d(zq_channels, channels, kernel_size=1)
        self.conv_b = SafeConv3d(zq_channels, channels, kernel_size=1)

    @staticmethod
    def make_cache() -> dict:
        return {"first": True}

    def forward(self, x: torch.Tensor, zq: torch.Tensor, cache: dict) -> torch.Tensor:
        def up(z: torch.Tensor, size) -> torch.Tensor:
            return torch.cat([F.interpolate(part, size=size, mode="nearest") for part in torch.split(z, 32, dim=1)], dim=1)

        if cache["first"]:
            first = F.interpolate(zq[:, :, :1], size=x[:, :, :1].shape[-3:], mode="nearest")
            zq = torch.cat([first, up(zq[:, :, 1:], x[:, :, 1:].shape[-3:])], dim=2) if zq.size(2) > 1 else first
        else:
            zq = up(zq, x.shape[-3:])
        cache["first"] = False
        return self.norm_layer(x) * self.conv_y(zq) + self.conv_b(zq)


class ResnetBlock(nn.Module):
    def __init__(self, cin: int, cout: int, zq_channels: int | None = None):
        super().__init__()
        self.cin, self.cout, self.zq = cin, cout, zq_channels is not None
        self.norm1 = SpatialNorm(cin, zq_channels) if self.zq else RMSNorm(cin)
        self.norm2 = SpatialNorm(cout, zq_channels) if self.zq else RMSNorm(cout)
        self.conv1 = CausalConv3d(cin, cout, 3)
        self.conv2 = CausalConv3d(cout, cout, 3)
        if cin != cout:
            self.nin_shortcut = SafeConv3d(cin, cout, kernel_size=1)

    def make_cache(self) -> dict:
        cache = {"conv1": CausalConv3d.make_cache(), "conv2": CausalConv3d.make_cache()}
        if self.zq:
            cache |= {"norm1": SpatialNorm.make_cache(), "norm2": SpatialNorm.make_cache()}
        return cache

    def forward(self, x: torch.Tensor, cache: dict, zq: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x, zq, cache["norm1"]) if self.zq else self.norm1(x)
        h = self.conv1(F.silu(h), cache["conv1"])
        h = self.norm2(h, zq, cache["norm2"]) if self.zq else self.norm2(h)
        h = self.conv2(F.silu(h), cache["conv2"])
        return (self.nin_shortcut(x) if self.cin != self.cout else x) + h


class Downsample(nn.Module):
    """2x in space (strided convolution plus the pixel-unshuffled average), and in time on the time levels (causal
    convolutions plus the average of frame pairs, the first segment keeping its first frame)."""

    def __init__(self, channels: int, time: bool):
        super().__init__()
        out = 2 * channels
        self.time = time
        self.unshuffle = nn.PixelUnshuffle(2)
        self.spatial_conv = SafeConv3d(channels, out, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        if time:
            self.temporal_conv = nn.ModuleList([CausalConv3d(out, out, (2, 1, 1)), CausalConv3d(out, out, (2, 1, 1), stride=(2, 1, 1))])
        self.linear = SafeConv3d(out, out, kernel_size=1)

    def make_cache(self) -> dict:
        return {"temporal_conv": [CausalConv3d.make_cache(), CausalConv3d.make_cache()]} if self.time else {}

    def forward(self, x: torch.Tensor, cache: dict) -> torch.Tensor:
        b, c, n, h, w = x.shape
        frames = self.unshuffle(x.permute(0, 2, 1, 3, 4).reshape(b * n, c, h, w))
        frames = frames.view(b * n, 2 * c, 2, h // 2, w // 2).mean(dim=2).view(b, n, 2 * c, h // 2, w // 2).permute(0, 2, 1, 3, 4)
        x = self.spatial_conv(x) + frames
        if not self.time:
            return self.linear(x)
        b, c, n, h, w = x.shape
        seq = x.permute(0, 3, 4, 1, 2).reshape(-1, c, n)
        if cache["temporal_conv"][0]["padding"] is None:
            first, rest = seq[..., :1], seq[..., 1:]
            pooled = torch.cat([first, F.avg_pool1d(rest, kernel_size=2, stride=2)], dim=-1) if rest.size(-1) else first
        else:
            pooled = F.avg_pool1d(seq, kernel_size=2, stride=2)
        pooled = pooled.reshape(b, h, w, c, -1).permute(0, 3, 4, 1, 2)
        y = self.temporal_conv[1](self.temporal_conv[0](x, cache["temporal_conv"][0]), cache["temporal_conv"][1])
        return self.linear(y + pooled)


class Upsample(nn.Module):
    """2x nearest in space with a convolutional residual, after 2x in time on the time levels (T + 1 frames become 2T + 1)."""

    def __init__(self, channels: int, time: bool):
        super().__init__()
        self.time = time
        self.spatial_conv = SafeConv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        if time:
            self.temporal_conv = CausalConv3d(channels, channels, (3, 1, 1))
        self.linear = SafeConv3d(channels, channels, kernel_size=1)

    def make_cache(self) -> dict:
        return {"temporal_conv": CausalConv3d.make_cache()} if self.time else {}

    def forward(self, x: torch.Tensor, cache: dict) -> torch.Tensor:
        if self.time:
            rep = x.repeat_interleave(2, dim=2)
            if cache["temporal_conv"]["padding"] is None:
                rep = rep[:, :, 1:]
            x = self.temporal_conv(rep, cache["temporal_conv"]) + rep
        x = F.interpolate(x, scale_factor=(1, 2, 2), mode="nearest")
        return self.linear(x + self.spatial_conv(x))


class Level(nn.Module):
    """One resolution of the encoder or decoder: its residual blocks, then its down- or upsample."""

    def __init__(self, blocks: list[ResnetBlock], resample: nn.Module | None, name: str):
        super().__init__()
        self.block = nn.ModuleList(blocks)
        self._resample = name if resample is not None else None
        if resample is not None:
            self.add_module(name, resample)

    def make_cache(self) -> dict:
        return {"block": [b.make_cache() for b in self.block], "resample": getattr(self, self._resample).make_cache() if self._resample else {}}

    def forward(self, x: torch.Tensor, cache: dict, zq: torch.Tensor | None = None) -> torch.Tensor:
        for block, c in zip(self.block, cache["block"]):
            x = block(x, c, zq)
        return getattr(self, self._resample)(x, cache["resample"]) if self._resample else x


class Mid(nn.Module):
    def __init__(self, channels: int, zq_channels: int | None):
        super().__init__()
        self.block_1 = ResnetBlock(channels, channels, zq_channels)
        self.block_2 = ResnetBlock(channels, channels, zq_channels)

    def make_cache(self) -> dict:
        return {"1": self.block_1.make_cache(), "2": self.block_2.make_cache()}

    def forward(self, x: torch.Tensor, cache: dict, zq: torch.Tensor | None = None) -> torch.Tensor:
        return self.block_2(self.block_1(x, cache["1"], zq), cache["2"], zq)


class Encoder(nn.Module):
    def __init__(self, cfg: KVAEConfig):
        super().__init__()
        ch, n = cfg.enc, len(cfg.enc)
        self.conv_in = CausalConv3d(3, ch[0], 3)
        levels, cin = [], ch[0]
        for i in range(n):
            blocks = []
            for _ in range(cfg.layers):
                blocks.append(ResnetBlock(cin, ch[i]))
                cin = ch[i]
            levels.append(Level(blocks, Downsample(cin, i in cfg.enc_time) if i < n - 1 else None, "downsample"))
            cin = 2 * ch[i] if i < n - 1 else cin
        self.down = nn.ModuleList(levels)
        self.mid = Mid(cin, None)
        self.norm_out = RMSNorm(cin)
        self.conv_out = CausalConv3d(cin, 2 * cfg.latent, 3)

    def make_cache(self) -> dict:
        return {"in": CausalConv3d.make_cache(), "down": [lv.make_cache() for lv in self.down], "mid": self.mid.make_cache(),
                "out": CausalConv3d.make_cache()}

    def forward(self, x: torch.Tensor, cache: dict) -> torch.Tensor:
        x = self.conv_in(x, cache["in"])
        for level, c in zip(self.down, cache["down"]):
            x = level(x, c)
        x = self.mid(x, cache["mid"])
        return self.conv_out(F.silu(self.norm_out(x)), cache["out"])


class Decoder(nn.Module):
    def __init__(self, cfg: KVAEConfig):
        super().__init__()
        ch, n, z = cfg.dec, len(cfg.dec), cfg.latent
        cin = ch[-1]
        self.conv_in = CausalConv3d(z, cin, 3)
        self.mid = Mid(cin, z)
        levels: list[Level] = []
        for i in reversed(range(n)):
            blocks = []
            for _ in range(cfg.layers + 1):
                blocks.append(ResnetBlock(cin, ch[i], z))
                cin = ch[i]
            levels.insert(0, Level(blocks, Upsample(cin, i in cfg.dec_time) if i else None, "upsample"))
        self.up = nn.ModuleList(levels)
        self.norm_out = SpatialNorm(cin, z)
        self.conv_out = CausalConv3d(cin, 3, 3)

    def make_cache(self) -> dict:
        return {"in": CausalConv3d.make_cache(), "mid": self.mid.make_cache(), "up": [lv.make_cache() for lv in self.up],
                "norm": SpatialNorm.make_cache(), "out": CausalConv3d.make_cache()}

    def forward(self, z: torch.Tensor, cache: dict) -> torch.Tensor:
        x = self.mid(self.conv_in(z, cache["in"]), cache["mid"], z)
        for i in reversed(range(len(self.up))):
            x = self.up[i](x, cache["up"][i], z)
        return self.conv_out(F.silu(self.norm_out(x, z, cache["norm"])), cache["out"])


class KVAE(nn.Module):
    """encode: [B, 3, 1 + 4k, H, W] in -1..1 (the release's pixels / 128 - 1) -> the latent mean [B, 64, 1 + k, H/16, W/16], unscaled;
    decode: the reverse. Both run segment pixel frames at a time (a multiple of 4; the result does not depend on it); check is
    called between segments (cancel)."""

    def __init__(self, cfg: KVAEConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)

    def encode(self, x: torch.Tensor, check: Callable[[], None] | None = None, segment: int = ENCODE_FRAMES) -> torch.Tensor:
        if segment % 4 or segment < 4:
            raise ValueError(f"a segment of {segment} frames is not a multiple of 4")
        cache = self.encoder.make_cache()
        lengths = [min(segment + 1, x.size(2))]
        left = x.size(2) - lengths[0]
        while left > 0:
            lengths.append(min(segment, left))
            left -= segment
        out = []
        for seg in torch.split(x, lengths, dim=2):
            if check is not None:
                check()
            out.append(self.encoder(seg, cache)[:, :self.cfg.latent])
        return torch.cat(out, dim=2)

    def decode(self, z: torch.Tensor, check: Callable[[], None] | None = None, segment: int = DECODE_FRAMES) -> torch.Tensor:
        if segment % 4 or segment < 4:
            raise ValueError(f"a segment of {segment} frames is not a multiple of 4")
        cache = self.decoder.make_cache()
        step = segment // 4
        n = z.size(2)
        if n == 1:
            lengths = [1]
        else:
            lengths = [step] * ((n - 1) // step) + ([(n - 1) % step] if (n - 1) % step else [])
            lengths[0] += 1
        out = []
        for seg in torch.split(z, lengths, dim=2):
            if check is not None:
                check()
            out.append(self.decoder(seg, cache))
        return torch.cat(out, dim=2)
