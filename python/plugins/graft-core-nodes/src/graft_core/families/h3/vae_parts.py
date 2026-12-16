"""Building blocks of the MiniMax H3 VAEs: the causal 3-D CNN encoder shared by the video and the image VAE, the ViT
decoder (3-D for video, 2-D for images) and the spatial tiling both of them ship with.

Ported from diffusers `autoencoder_kl_minimax_h3.py` and `autoencoder_kl_minimax_h3_image.py` (Apache-2.0, Copyright The
MiniMax and HuggingFace Teams; configs/minimax_h3/SOURCE.md). Module names follow the published single-file checkpoints
(`encoder.down.<i>.block.<j>`, `nin_shortcut`, `decoder.x_embedder`, fused `attn.to_qkv` and `ff.w1`), so weights load
without renaming; everything that shapes can tell (widths, depths, heads, patch sizes) is read from the file.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SPATIAL_FACTORS = (2, 2, 2, 2, 1, 1)  # per encoder level; not visible in the weights
TEMPORAL_FACTORS = (1, 2, 2, 1, 1, 1)
GROUPS = 32
HEAD_DIM = 64
TILE = 256  # upstream default tile (pixels) and minimum overlap: the released outputs are the tiled ones
TILE_OVERLAP = 64
# Fused projections of the published files: `to_qkv` rows interleave per head ([q k v] of head 0, then head 1, ...),
# `ff.w1` rows are [gate; value]. Settled on the H3-Image VAE file: a 256 px round trip is 34.0 dB this way, 12-18 dB
# with stacked rows or the gate second.
QKV_INTERLEAVED = True
GATE_FIRST = True


# ---- encoder -------------------------------------------------------------------------------------------------------


class CausalConv3d(nn.Conv3d):
    """Reflect padding in space, causal zero padding in time (`temporal_padding` frames in front)."""

    def __init__(self, cin: int, cout: int, kernel: int, stride=1, spatial_padding: int = 0, temporal_padding: int = 0):
        super().__init__(cin, cout, kernel_size=kernel, stride=stride, padding=0)
        self.spatial_padding, self.temporal_padding = spatial_padding, temporal_padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.spatial_padding:
            p = self.spatial_padding
            x = F.pad(x, (p, p, p, p, 0, 0), mode="reflect")
        if self.temporal_padding:
            x = F.pad(x, (0, 0, 0, 0, self.temporal_padding, 0))
        return F.conv3d(x, self.weight, self.bias, stride=self.stride)


class FrameGroupNorm(nn.GroupNorm):
    """Group norm per latent frame (statistics never mix across time)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        y = super().forward(x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w))
        return y.view(b, t, c, h, w).permute(0, 2, 1, 3, 4)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.norm1 = FrameGroupNorm(GROUPS, cin, eps=1e-6)
        self.conv1 = CausalConv3d(cin, cout, 3, spatial_padding=1, temporal_padding=2)
        self.norm2 = FrameGroupNorm(GROUPS, cout, eps=1e-6)
        self.conv2 = CausalConv3d(cout, cout, 3, spatial_padding=1, temporal_padding=2)
        self.nin_shortcut = CausalConv3d(cin, cout, 1) if cin != cout else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return (x if self.nin_shortcut is None else self.nin_shortcut(x)) + h


class Downsample(nn.Module):
    """Strided 3x3x3 convolution; a spatial stride of 2 pads bottom/right by one (output = ceil(size / 2))."""

    def __init__(self, ch: int, temporal: int, spatial: int):
        super().__init__()
        self.spatial = spatial
        self.conv = CausalConv3d(ch, ch, 3, stride=(temporal, spatial, spatial), temporal_padding=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.spatial == 2:
            x = F.pad(x, (0, 1, 0, 1, 0, 0), mode="reflect")
        return self.conv(x)


class DownLevel(nn.Module):
    def __init__(self, cin: int, cout: int, layers: int, temporal: int, spatial: int):
        super().__init__()
        self.block = nn.ModuleList([ResBlock(cin if i == 0 else cout, cout) for i in range(layers)])
        self.downsample = Downsample(cout, temporal, spatial) if temporal * spatial > 1 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.block:
            x = block(x)
        return x if self.downsample is None else self.downsample(x)


class Encoder3d(nn.Module):
    """`[B, 3, F, H, W]` -> `[B, 2 * latent, T, H / 16, W / 16]` moments."""

    def __init__(self, widths: tuple[int, ...], layers: int, out_channels: int):
        super().__init__()
        self.conv_in = CausalConv3d(3, widths[0], 3, spatial_padding=1, temporal_padding=2)
        ins = (widths[0],) + tuple(widths[:-1])
        self.down = nn.ModuleList([DownLevel(ins[i], widths[i], layers, TEMPORAL_FACTORS[i], SPATIAL_FACTORS[i]) for i in range(len(widths))])
        self.norm_out = FrameGroupNorm(GROUPS, widths[-1], eps=1e-6)
        self.conv_out = CausalConv3d(widths[-1], out_channels, 3, spatial_padding=1, temporal_padding=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        for level in self.down:
            x = level(x)
        return self.conv_out(F.silu(self.norm_out(x)))


def encoder_config(shapes: dict[str, tuple[int, ...]]) -> dict:
    """Encoder widths, layers per level and moment channels from the file's shapes (prefix `encoder.` stripped)."""
    levels = sorted({int(k.split(".")[1]) for k in shapes if k.startswith("down.")})
    if len(levels) != len(SPATIAL_FACTORS):
        raise ValueError(f"the encoder has {len(levels)} levels, the MiniMax H3 encoder {len(SPATIAL_FACTORS)}")
    widths = tuple(shapes[f"down.{i}.block.0.conv1.weight"][0] for i in levels)
    layers = len({k.split(".")[3] for k in shapes if k.startswith("down.0.block.")})
    return {"widths": widths, "layers": layers, "out_channels": shapes["conv_out.weight"][0]}


# ---- ViT decoder ---------------------------------------------------------------------------------------------------


def rope_angles(sizes: tuple[int, ...], rot_dim: int, theta: float, extra: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """cos / sin `[1, S, 1, rot_dim]` over a grid of `sizes` (coordinates normalised to [-1, 1) per axis, times 2 pi),
    followed by `extra` tokens at position 0."""
    axes = len(sizes)
    inv_freq = 1.0 / theta ** torch.arange(0, 1, 2 * axes / rot_dim, dtype=torch.float32, device=device)
    grids = [2.0 * (torch.arange(0.5, n, dtype=torch.float32, device=device) / n) - 1.0 for n in sizes]
    pos = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, axes - 1)
    pos = torch.cat([pos, pos.new_zeros(extra, axes)])
    angles = (2.0 * math.pi * pos[:, :, None] * inv_freq[None, None, :]).flatten(1, 2).tile(2)
    return angles.cos()[None, :, None], angles.sin()[None, :, None]


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = cos.shape[-1]
    rot, keep = x[..., :d], x[..., d:]
    first, second = rot.chunk(2, dim=-1)
    return torch.cat([rot * cos + torch.cat([-second, first], dim=-1) * sin, keep], dim=-1)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.to_qkv = nn.Linear(dim, 3 * dim)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        b, s, _ = x.shape
        qkv = self.to_qkv(x)
        qkv = qkv.view(b, s, self.heads, 3, -1).transpose(2, 3) if QKV_INTERLEAVED else qkv.view(b, s, 3, self.heads, -1)
        q, k, v = qkv.unbind(2)
        d = q.shape[-1]
        q = F.rms_norm(q.float(), (d,), eps=1e-5).to(x.dtype)  # Q/K normalised in float32, as upstream
        k = F.rms_norm(k.float(), (d,), eps=1e-5).to(x.dtype)
        cos, sin = (t.to(x.dtype) for t in rope)
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        return self.to_out(attention(q, k, v, layout="bshd").flatten(2))


class FeedForward(nn.Module):
    def __init__(self, dim: int, inner: int):
        super().__init__()
        self.w1 = nn.Linear(dim, 2 * inner)
        self.w2 = nn.Linear(inner, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w1(x).chunk(2, dim=-1)
        gate, value = (a, b) if GATE_FIRST else (b, a)
        return self.w2(F.silu(gate) * value)


class Block(nn.Module):
    """Pre-norm block; norms and the residual stream stay in float32, the projections run in the compute dtype."""

    def __init__(self, dim: int, heads: int, inner: int):
        super().__init__()
        self.norm1 = nn.RMSNorm(dim, eps=1e-5)
        self.attn = Attention(dim, heads)
        self.scale1 = nn.Parameter(torch.zeros(dim))
        self.norm2 = nn.RMSNorm(dim, eps=1e-5)
        self.ff = FeedForward(dim, inner)
        self.scale2 = nn.Parameter(torch.zeros(dim))

    def forward(self, h: torch.Tensor, rope) -> torch.Tensor:
        dt = self.attn.to_qkv.weight.dtype
        h = h + self.attn(self.norm1(h.float()).to(dt), rope) * self.scale1
        return h + self.ff(self.norm2(h.float()).to(dt)) * self.scale2


class ViTDecoder(nn.Module):
    """Every latent cell is one token; register tokens and one zero token (all at position 0) join the full
    self-attention and are dropped before `proj_out` expands each token into a `patch_t x patch x patch` pixel block.
    `axes` is 3 for video (t, h, w), 2 for images (h, w)."""

    def __init__(self, *, latent: int, dim: int, layers: int, inner: int, patch: int, patch_t: int, axes: int, rope_ratio: float,
                 registers: int, mask_token: bool, theta: float = 100.0):
        super().__init__()
        self.patch, self.patch_t, self.axes, self.registers, self.theta = patch, patch_t, axes, registers, theta
        self.rot_dim = int(HEAD_DIM * rope_ratio)
        self.x_embedder = nn.Linear(latent, dim)
        self.register_tokens = nn.Parameter(torch.zeros(1, registers, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim)) if mask_token else None  # in the file, unused at inference
        self.transformer_blocks = nn.ModuleList([Block(dim, dim // HEAD_DIM, inner) for _ in range(layers)])
        self.norm_out = nn.LayerNorm(dim, eps=1e-5)
        self.proj_out = nn.Linear(dim, 3 * patch_t * patch * patch)

    def forward(self, z: torch.Tensor, check: Callable[[], None] | None = None) -> torch.Tensor:
        sizes = tuple(z.shape[2:])
        b, c = z.shape[:2]
        dt = self.x_embedder.weight.dtype
        h = self.x_embedder(z.reshape(b, c, -1).transpose(1, 2).to(dt))
        n = h.shape[1]
        h = torch.cat([h, self.register_tokens.expand(b, -1, -1).to(h.dtype), torch.zeros_like(h[:, :1])], dim=1)
        rope = rope_angles(sizes, self.rot_dim, self.theta, self.registers + 1, h.device)
        for block in self.transformer_blocks:
            h = block(h, rope)
            if check is not None:
                check()
        h = self.proj_out(self.norm_out(h.float()).to(self.proj_out.weight.dtype))[:, :n]
        p, pt = self.patch, self.patch_t
        if self.axes == 3:
            t, hh, ww = sizes
            h = h.view(b, t, hh, ww, 3, pt, p, p).permute(0, 4, 1, 5, 2, 6, 3, 7)
            return h.reshape(b, 3, t * pt, hh * p, ww * p)
        hh, ww = sizes
        h = h.view(b, hh, ww, 3, p, p).permute(0, 3, 1, 4, 2, 5)
        return h.reshape(b, 3, hh * p, ww * p)


def decoder_config(shapes: dict[str, tuple[int, ...]], *, axes: int) -> dict:
    """ViT decoder sizes from the file's shapes (prefix `decoder.` stripped, blocks named `transformer_blocks`)."""
    dim, latent = shapes["x_embedder.weight"]
    layers = len({k.split(".")[1] for k in shapes if k.startswith("transformer_blocks.")})
    out = shapes["proj_out.weight"][0] // 3
    patch_t = 4 if axes == 3 else 1
    patch = math.isqrt(out // patch_t)
    if 3 * patch_t * patch * patch != shapes["proj_out.weight"][0] or dim % HEAD_DIM:
        raise ValueError(f"decoder proj_out {shapes['proj_out.weight']} does not fit a {axes}-D ViT decoder of width {dim}")
    return {"latent": latent, "dim": dim, "layers": layers, "inner": shapes["transformer_blocks.0.ff.w2.weight"][1], "patch": patch,
            "patch_t": patch_t, "axes": axes, "rope_ratio": 0.75 if axes == 3 else 0.5,
            "registers": shapes["register_tokens"][1], "mask_token": "mask_token" in shapes}


def decoder_names(shapes: dict) -> dict:
    """Decoder keys with the 24-layer variant's `blocks.` spelled `transformer_blocks.` (prefix `decoder.` stripped)."""
    return {("transformer_blocks." + k[7:] if k.startswith("blocks.") else k): v for k, v in shapes.items()}


# ---- tiling (upstream geometry: tiles cover the frame exactly, overlaps widened in latent steps) -----------------


def split_tiles(length: int, tile: int, overlap: int, step: int) -> tuple[list[int], list[int], list[int]]:
    if tile >= length:
        return [0], [length], []
    n = math.ceil(length / tile)
    while tile * n - overlap * (n - 1) - length < 0:
        n += 1
    overlaps = [overlap] * (n - 1)
    for i in range((tile * n - sum(overlaps) - length) // step):
        overlaps[i % (n - 1)] += step
    starts = [0]
    for i in range(n - 1):
        starts.append(starts[-1] + tile - overlaps[i])
    return starts, [tile] * n, overlaps


def blend(a: torch.Tensor, b: torch.Tensor, extent: int, dim: int) -> torch.Tensor:
    extent = min(a.shape[dim], b.shape[dim], extent)
    if extent <= 0:
        return b
    pos = torch.arange(extent, device=b.device, dtype=b.dtype)
    shape = [1] * a.ndim
    shape[dim] = extent
    mixed = a.narrow(dim, a.shape[dim] - extent, extent) * (1 - pos / extent).view(shape) + b.narrow(dim, 0, extent) * (pos / extent).view(shape)
    return mixed if extent == b.shape[dim] else torch.cat([mixed, b.narrow(dim, extent, b.shape[dim] - extent)], dim=dim)


def stitch(tiles: list[list[torch.Tensor]], h_overlaps: list[int], w_overlaps: list[int]) -> torch.Tensor:
    rows = []
    for i, row in enumerate(tiles):
        out = []
        for j, tile in enumerate(row):
            if i > 0:
                tile = blend(tiles[i - 1][j], tile, h_overlaps[i - 1], -2)
            if j > 0:
                tile = blend(row[j - 1], tile, w_overlaps[j - 1], -1)
            if i < len(tiles) - 1:
                tile = tile[..., : tile.shape[-2] - h_overlaps[i], :]
            if j < len(row) - 1:
                tile = tile[..., : tile.shape[-1] - w_overlaps[j]]
            out.append(tile)
        rows.append(torch.cat(out, dim=-1))
    return torch.cat(rows, dim=-2)


def tile_geometry(tile: int | None, overlap: int, ratio: int) -> tuple[int, int]:
    """The node's tile request in pixels -> (tile, min overlap), both whole latent cells; None is the upstream default, and
    so is a larger tile: the decoder's positions span a tile from edge to edge, so on a larger one its 16 px blocks no
    longer meet and the picture shows a grid."""
    if tile is None or int(tile) > TILE:
        return TILE, TILE_OVERLAP
    tile = max(ratio, int(tile) // ratio * ratio)
    return tile, min(tile - ratio, max(0, int(overlap) // ratio * ratio))


def tiled(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, *, tile: int, overlap: int, ratio: int, scale: float,
          check: Callable[[], None] | None = None) -> torch.Tensor:
    """Run `fn` over spatial tiles of `x` laid out in pixel space and stitch the outputs. `scale` maps input cells to
    pixels (1 when `x` is in pixels and `fn` encodes, `ratio` when `x` is a latent and `fn` decodes)."""
    height, width = round(x.shape[-2] * scale), round(x.shape[-1] * scale)
    ys, yl, yo = split_tiles(height, tile, overlap, ratio)
    xs, xl, xo = split_tiles(width, tile, overlap, ratio)
    div = int(scale)
    rows = []
    for i0, il in zip(ys, yl):
        row = []
        for j0, jl in zip(xs, xl):
            row.append(fn(x[..., i0 // div: (i0 + il) // div, j0 // div: (j0 + jl) // div]))
            if check is not None:
                check()
        rows.append(row)
    out_div = 1 if div > 1 else ratio  # decode output is in pixels, encode output in latent cells
    return stitch(rows, [o // out_div for o in yo], [o // out_div for o in xo])
