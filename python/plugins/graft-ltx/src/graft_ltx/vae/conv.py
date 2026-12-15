"""LTX-2.5 convolutional video VAE in the original single-file key layout.

Blocks come from the file's own block list (`res_x`, `compress_{space,time,all}[_res]`), so the network follows the
file. The encoder is causal in time; the decoder is not (`causal_decoder: false`). Latents are 128 channels, 32x in
space (4x patch, 3 stride-2 stages... as the block list says) and 8x in time (`frames % 8 == 1`).

Ported from diffusers (Apache-2.0) `autoencoder_kl_ltx2.py`; see SOURCE.md. `encode_chunked` and `decode_chunked` run the same
networks a few frames at a time with the result of one whole pass (`Stream` carries what a layer needs from its neighbours).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

EPS = 1e-8
PATCH = 4
STRIDES = {"space": (1, 2, 2), "time": (2, 1, 1), "all": (2, 2, 2)}

DEFAULT_ENCODER = [["res_x", {"num_layers": 4}], ["compress_space_res", {"multiplier": 2}], ["res_x", {"num_layers": 6}],
                   ["compress_time_res", {"multiplier": 2}], ["res_x", {"num_layers": 4}], ["compress_all_res", {"multiplier": 2}],
                   ["res_x", {"num_layers": 2}], ["compress_all_res", {"multiplier": 1}], ["res_x", {"num_layers": 2}]]
DEFAULT_DECODER = [["res_x", {"num_layers": 4}], ["compress_space", {"multiplier": 2}], ["res_x", {"num_layers": 6}],
                   ["compress_time", {"multiplier": 2}], ["res_x", {"num_layers": 4}], ["compress_all", {"multiplier": 1}],
                   ["res_x", {"num_layers": 2}], ["compress_all", {"multiplier": 2}], ["res_x", {"num_layers": 2}]]


def pixel_norm(x: torch.Tensor) -> torch.Tensor:
    """Per-position RMS normalisation over channels (no parameters)."""
    ms = x.pow(2).sum(1, keepdim=True, dtype=torch.float32) / x.shape[1]  # no full float32 copy of x
    return x * torch.rsqrt(ms + EPS).to(x.dtype)


class Stream:
    """What the layers of one chunked run remember between chunks: the last input frames of a convolution, and the frames of
    a residual path that wait for the branch beside it. A causal layer returns as many frames as it gets; one that also looks
    ahead returns one fewer at first and the rest with the end of its input."""

    def __init__(self):
        self.last = False  # whether the next layer call gets the end of its input
        self.tails: dict[nn.Module, torch.Tensor] = {}
        self.waiting: dict[nn.Module, torch.Tensor] = {}
        self.started: set[nn.Module] = set()

    def padded(self, module: nn.Module, x: torch.Tensor, kernel: int, causal: bool) -> torch.Tensor:
        """The input of a time-valid convolution for this chunk: the remembered frames, `x`, and the end padding."""
        ahead = 0 if causal else (kernel - 1) // 2
        tail = self.tails.get(module)
        if tail is not None:
            x = torch.cat([tail, x], dim=2)
        elif x.shape[2]:
            x = torch.cat([x[:, :, :1].expand(-1, -1, kernel - 1 - ahead, -1, -1), x], dim=2)
        if x.shape[2]:
            self.tails[module] = x[:, :, -(kernel - 1):].clone()
        if self.last and ahead:
            x = torch.cat([x, x[:, :, -1:].expand(-1, -1, ahead, -1, -1)], dim=2)
        return x

    def beside(self, module: nn.Module, x: torch.Tensor, frames: int) -> torch.Tensor:
        """The first `frames` frames of the residual path that have not been used yet."""
        old = self.waiting.pop(module, None)
        if old is not None:
            x = torch.cat([old, x], dim=2)
        if x.shape[2] > frames:
            self.waiting[module] = x[:, :, frames:].clone()
        return x[:, :, :frames]

    def starts(self, module: nn.Module, x: torch.Tensor) -> bool:
        """Whether `x` holds the first frames this layer makes."""
        new = x.shape[2] > 0 and module not in self.started
        if new:
            self.started.add(module)
        return new


class CausalConv3d(nn.Module):
    """A 3-D convolution padded by replicating the first frame (causal) or both end frames, in time; zero padding in space."""

    def __init__(self, cin: int, cout: int, kernel: int = 3):
        super().__init__()
        self.kernel, self.cout = kernel, cout
        self.conv = nn.Conv3d(cin, cout, kernel, padding=(0, kernel // 2, kernel // 2))

    def forward(self, x: torch.Tensor, causal: bool = True, stream: Stream | None = None) -> torch.Tensor:
        k = self.kernel
        if k > 1 and stream is not None:
            x = stream.padded(self, x, k, causal)
            if x.shape[2] < k:
                return x.new_zeros(x.shape[0], self.cout, 0, *x.shape[3:])
        elif k > 1:
            if causal:
                x = torch.cat([x[:, :, :1].expand(-1, -1, k - 1, -1, -1), x], dim=2)
            else:
                p = (k - 1) // 2
                x = torch.cat([x[:, :, :1].expand(-1, -1, p, -1, -1), x, x[:, :, -1:].expand(-1, -1, p, -1, -1)], dim=2)
        return self.conv(x)


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = CausalConv3d(channels, channels)
        self.conv2 = CausalConv3d(channels, channels)

    def forward(self, x: torch.Tensor, causal: bool = True, stream: Stream | None = None) -> torch.Tensor:
        h = self.conv1(F.silu(pixel_norm(x)), causal, stream)
        h = self.conv2(F.silu(pixel_norm(h)), causal, stream)
        return (x if stream is None else stream.beside(self, x, h.shape[2])) + h


class ResStack(nn.Module):
    """`res_x`: `num_layers` residual blocks in `res_blocks`."""

    def __init__(self, channels: int, layers: int):
        super().__init__()
        self.res_blocks = nn.ModuleList([ResBlock(channels) for _ in range(layers)])

    def forward(self, x: torch.Tensor, causal: bool = True, stream: Stream | None = None) -> torch.Tensor:
        for block in self.res_blocks:
            x = block(x, causal, stream)
        return x


def space_to_depth(x: torch.Tensor, s: tuple[int, int, int]) -> torch.Tensor:
    """`[B, C, F, H, W]` -> `[B, C * s0 * s1 * s2, F / s0, H / s1, W / s2]`, channel order (c, s0, s1, s2)."""
    return (x.unflatten(4, (-1, s[2])).unflatten(3, (-1, s[1])).unflatten(2, (-1, s[0]))
            .permute(0, 1, 3, 5, 7, 2, 4, 6).flatten(1, 4))


def depth_to_space(x: torch.Tensor, s: tuple[int, int, int]) -> torch.Tensor:
    return (x.reshape(x.shape[0], -1, s[0], s[1], s[2], *x.shape[2:]).permute(0, 1, 5, 2, 6, 3, 7, 4)
            .flatten(6, 7).flatten(4, 5).flatten(2, 3))


class Downsample(nn.Module):
    """`compress_*`: a causal conv, then space/time folded into channels, plus a group-mean residual for `*_res`."""

    def __init__(self, cin: int, cout: int, stride: tuple[int, int, int], residual: bool):
        super().__init__()
        self.stride, self.residual = stride, residual
        prod = math.prod(stride)
        self.group = cin * prod // cout
        self.conv = CausalConv3d(cin, cout // prod)

    def forward(self, x: torch.Tensor, causal: bool = True, stream: Stream | None = None) -> torch.Tensor:
        s = self.stride
        if s[0] > 1 and (stream is None or stream.starts(self, x)):
            x = torch.cat([x[:, :, : s[0] - 1], x], dim=2)
        h = space_to_depth(self.conv(x, causal, stream), s)
        if self.residual:
            h = h + space_to_depth(x, s).unflatten(1, (-1, self.group)).mean(2)
        return h


class Upsample(nn.Module):
    """`compress_*` of the decoder: a causal conv, then channels unfolded into space/time (dropping the leading duplicate
    frames), plus an optional channel-repeat residual."""

    def __init__(self, cin: int, stride: tuple[int, int, int], multiplier: int, residual: bool):
        super().__init__()
        self.stride, self.residual, self.multiplier = stride, residual, multiplier
        self.conv = CausalConv3d(cin, cin * math.prod(stride) // multiplier)

    def forward(self, x: torch.Tensor, causal: bool = False, stream: Stream | None = None) -> torch.Tensor:
        s = self.stride
        h = self.conv(x, causal, stream)
        if stream is not None and self.residual:
            x = stream.beside(self, x, h.shape[2])
        if not h.shape[2]:
            return h.new_zeros(h.shape[0], h.shape[1] // math.prod(s), 0, h.shape[3] * s[1], h.shape[4] * s[2])
        skip = s[0] - 1 if stream is None or stream.starts(self, h) else 0
        h = depth_to_space(h, s)[:, :, skip:]
        if self.residual:
            h = h + depth_to_space(x, s).repeat(1, math.prod(s) // self.multiplier, 1, 1, 1)[:, :, skip:]
        return h


def _kind(name: str) -> tuple[str, bool]:
    base = name[:-4] if name.endswith("_res") else name
    return base, name.endswith("_res")


class Encoder(nn.Module):
    def __init__(self, blocks: list, base: int = 128, latent: int = 128):
        super().__init__()
        self.conv_in = CausalConv3d(3 * PATCH * PATCH, base)
        c = base
        mods = []
        for name, params in blocks:
            if name == "res_x":
                mods.append(ResStack(c, int(params["num_layers"])))
                continue
            kind, residual = _kind(name)
            out = c * int(params.get("multiplier", 1))
            mods.append(Downsample(c, out, STRIDES[kind.split("_", 1)[1]], residual))
            c = out
        self.down_blocks = nn.ModuleList(mods)
        self.conv_out = CausalConv3d(c, latent + 1)
        self.latent = latent

    def forward(self, x: torch.Tensor, causal: bool = True, stream: Stream | None = None) -> torch.Tensor:
        """Pixels `[B, 3, F, H, W]` in -1..1 -> posterior mean `[B, 128, F', H', W']`."""
        b, c, f, h, w = x.shape
        p = PATCH
        x = x.reshape(b, c, f, h // p, p, w // p, p).permute(0, 1, 6, 4, 2, 3, 5).flatten(1, 3)
        x = self.conv_in(x, causal, stream)
        for block in self.down_blocks:
            x = block(x, causal, stream)
        x = self.conv_out(F.silu(pixel_norm(x)), causal, stream)
        return x[:, : self.latent]


class Decoder(nn.Module):
    def __init__(self, blocks: list, width: int, latent: int = 128, residual: bool | None = None):
        super().__init__()
        self.conv_in = CausalConv3d(latent, width)
        c = width
        mods = []
        for name, params in reversed(blocks):
            if name == "res_x":
                mods.append(ResStack(c, int(params["num_layers"])))
                continue
            kind, res = _kind(name)
            mult = int(params.get("multiplier", 1))
            flag = bool(params["residual"]) if "residual" in params else (res if residual is None else residual)
            mods.append(Upsample(c, STRIDES[kind.split("_", 1)[1]], mult, flag))
            c //= mult
        self.up_blocks = nn.ModuleList(mods)
        self.conv_out = CausalConv3d(c, 3 * PATCH * PATCH)

    def forward(self, z: torch.Tensor, causal: bool = False) -> torch.Tensor:
        """Denormalised latents `[B, 128, F', H', W']` -> pixels `[B, 3, (F'-1)*8+1, H, W]` in about -1..1."""
        x = self.conv_in(z, causal)
        for block in self.up_blocks:
            x = block(x, causal)
        return self.to_pixels(x, causal)

    def to_pixels(self, x: torch.Tensor, causal: bool = False, stream: Stream | None = None) -> torch.Tensor:
        x = self.conv_out(F.silu(pixel_norm(x)), causal, stream)
        b, _, f, h, w = x.shape
        p = PATCH
        x = x.reshape(b, 3, p, p, f, h, w).permute(0, 1, 4, 5, 3, 6, 2)  # (c, f, h, q, w, r): r = width offset
        return x.reshape(b, 3, f, h * p, w * p)


def encode_chunked(encoder: Encoder, x: torch.Tensor, frames: int, check: Callable | None = None) -> torch.Tensor:
    """`encoder(x)` with at most `frames` (a multiple of 8) new frames of `x` at a time; the first chunk has one more."""
    stream, out = Stream(), []
    for part in x.tensor_split(tuple(range(frames + 1, x.shape[2], frames)), dim=2):
        out.append(encoder(part, causal=True, stream=stream))
        if check is not None:
            check()
    return torch.cat(out, dim=2)


def decode_chunked(decoder: Decoder, z: torch.Tensor, frames: int, check: Callable | None = None) -> torch.Tensor:
    """`decoder(z)` with the activations of about `frames` latent frames at a time. Every layer is a stage that takes what the
    one before it has ready: what the look-ahead held back comes out in pieces too, not as one long last chunk."""
    stream, scale = Stream(), 1

    def stage(layer: Callable, pieces: Iterator, most: int) -> Iterator:
        for x, last in pieces:
            stream.last = last
            y = layer(x, False, stream)
            del x  # nothing here keeps a piece alive while the stages after it work
            parts = list(y.split(most, dim=2)) if y.shape[2] else [y] * last
            del y
            while parts:
                yield parts.pop(0), last and not parts

    if z.shape[2] <= frames:
        return decoder(z, causal=False)
    chunks = z.split(frames, dim=2)
    pieces = stage(decoder.conv_in, ((x, i == len(chunks) - 1) for i, x in enumerate(chunks)), frames)
    for block in decoder.up_blocks:
        for layer in block.res_blocks if isinstance(block, ResStack) else (block,):
            scale *= layer.stride[0] if isinstance(layer, Upsample) else 1
            pieces = stage(layer, pieces, frames * scale)
    out = []
    for x, _ in stage(decoder.to_pixels, pieces, frames * scale):
        out.append(x)
        if check is not None:
            check()
    return torch.cat(out, dim=2)


def block_list(config: dict[str, Any], which: str) -> list:
    """The file's `encoder` / `decoder` block list (two config layouts), or the LTX-2.5 default."""
    vae = config.get("vae", {}) if isinstance(config, dict) else {}
    if which == "encoder":
        blocks = vae.get("encoder_blocks") or (vae.get("encoder") or {}).get("blocks")
        return [[n, dict(p)] for n, p in (blocks or DEFAULT_ENCODER)]
    blocks = vae.get("decoder_blocks")
    return [[n, dict(p)] for n, p in (blocks or DEFAULT_DECODER)]
