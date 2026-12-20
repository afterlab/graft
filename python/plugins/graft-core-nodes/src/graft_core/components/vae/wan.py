"""Wan-family causal 3-D VAEs in the original single-file key layout: the Wan 2.1 VAE (the same architecture as the
Qwen-Image VAE, seam SM4: one implementation serves Wan 2.1, Qwen-Image, Krea 2 and Anima; the Wan 2.1 and Qwen-Image
files hold different weights), its RGBA Qwen-Image-Layered variant (4 image channels), the Qwen-Image 2.1 VAE (64 latent
channels, x16, RGBA, residual levels with parameter-free average-down / duplicate-up shortcuts, frame-wise 1x3x3 kernels)
and the Wan 2.2 VAE (48 latent channels, residual levels with causal 3-D kernels, a 2x2 pixel-unshuffle around the
network: stride 4 in time, 16 in space).

The architecture is read from the tensor shapes (`config_from_shapes`), so decoder-only files and other widths load too.
Ported from diffusers (Apache-2.0: `autoencoder_kl_wan.py`, `autoencoder_kl_qwenimage.py`,
`autoencoder_kl_qwenimage21.py`) and Wan-Video/Wan2.1 `wan/modules/vae.py` and Wan-Video/Wan2.2 `wan/modules/vae2_2.py` (Apache-2.0); see SOURCE.md.

Clips are encoded causally: frame 0 alone, then chunks of `temporal` frames (4), with every causal convolution's last
two input frames carried to the next chunk; decoding goes one latent frame at a time the same way. A single frame takes
no cache at all, and with one frame and no cache a causal convolution's earlier temporal taps only ever see the zero
padding, so it runs as a 2-D convolution with the last temporal kernel slice and the spatial padding inside the conv (no
padded copy). Set `GRAFT_VAE_FAST_FRAME=0` to run the padded 3-D path instead (for timing and comparison).

`encode` / `decode_all` run through `graft_core.video.tiling`: the input stays on the CPU and each chunk is moved to the
device just in time; decoded chunks go through one pinned staging buffer into a preallocated CPU output, post-processed
in place. The spatial tile comes from an activation estimate against the free memory (it grows from its minimum while it fits;
a requested tile size caps it), and an out-of-memory failure retries with the next smaller plan after the except block.
Spatial tiles are blended with linear ramps. Chunking in time is exact in the maths (the causal cache carries across
chunks), but the kernels round differently for another number of frames, and a video codec takes other decisions from there: a
clip decoded four latent frames at a time was 60 dB from the same clip one at a time, the saved files 34 to 39 dB. So a
chunk is one latent frame whatever memory is free, and a large card gives the file a small one gives.
Longer chunks (`chunk`) save at most 5 % of the time and need two to three times the memory.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import graft as g
import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention
from graft_core.video import tiling

log = logging.getLogger("graft.vae")

LOADER = "graft_core.wan_vae"
PREFIXES = ("first_stage_model.", "vae.", "ae.")
CACHE_T = 2  # input frames every causal convolution carries to the next chunk

# Per-channel latent statistics: model-space latents are (z - mean) / std.
NORMS: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {
    16: (  # Wan 2.1 / Qwen-Image
        (-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
         0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921),
        (2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
         3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160),
    ),
    64: (  # Qwen-Image 2.1
        (0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722, 1.8873, -1.7177, -0.6510, 0.2732, 0.7562,
         -0.6163, -1.0277, 3.8363, 2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464, -0.5236, 1.2826,
         3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955, -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751,
         -0.1076, 1.7376, -1.0914, -1.9435, -0.2784, -1.3680, 0.4809, -0.4433, 0.3764, 0.5729, -2.0595, 1.0960,
         -1.3260, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505, 0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562,
         0.0304),
        (3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910, 3.0785, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675,
         3.7320, 5.0756, 3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489, 3.4896, 3.8513, 3.9323,
         3.4719, 3.7498, 4.2830, 3.5694, 4.2467, 3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125,
         3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875, 3.9624, 4.0168, 3.5643, 4.0550, 5.5614,
         4.2963, 4.4080, 3.4959, 3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161),
    ),
    48: (  # Wan 2.2 (Wan-AI/Wan2.2-TI2V-5B-Diffusers vae/config.json)
        (-0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813, 0.0891, 0.1570,
         -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502, -0.2055,
         -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230, -0.0313, -0.1649, 0.0117, 0.0723, -0.2839,
         -0.2083, -0.0520, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667),
        (0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901, 0.6885,
         0.6165, 0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659, 0.7069, 0.5338,
         0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458,
         1.6887, 0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744),
    ),
}

# Activation estimate (bytes = positions x top-level width x itemsize x factor): live full-resolution maps per output
# frame at a chunk's peak, and the causal cache (CACHE_T frames per cached convolution at the top level, plus the lower
# levels' share). Fitted to measured peaks in bf16 (832x480 and 1280x704, 1 to 4 latent frames); the Wan 2.2 decoder (patch 2)
# holds more per position. `dev/graft_core_dev/checks/wan_vae_memory.py` keeps the measurements.
ACT_DECODE, ACT_DECODE_PATCHED, ACT_ENCODE = 8.0, 13.0, 8.0
CACHE_SHARE, CACHE_SHARE_PATCHED = 2.5, 3.5
WORKSPACE_SHARE = 0.6  # of the card: the most a decode asks other models to leave for it


def fast_frame() -> bool:
    """The single-frame fast path (on unless `GRAFT_VAE_FAST_FRAME=0`); read per call so a run can switch it."""
    return os.environ.get("GRAFT_VAE_FAST_FRAME", "1") != "0"


# --- layers -------------------------------------------------------------------------------------------------------


class CausalConv3d(nn.Conv3d):
    """A 3-D convolution padded only towards the past in time. `cache` holds the previous chunk's last input frames,
    which replace that much of the zero padding."""

    def __init__(self, cin: int, cout: int, kernel, stride=1, padding=0):
        super().__init__(cin, cout, kernel, stride=stride, padding=padding)
        pt, ph, pw = self.padding
        self.tpad, self.spad = 2 * pt, (ph, pw)
        self.padding = (0, 0, 0)

    def forward(self, x: torch.Tensor, cache: torch.Tensor | None = None) -> torch.Tensor:
        kt = self.kernel_size[0]
        if fast_frame() and self.tpad == kt - 1 and (cache is None or kt == 1):
            if x.shape[2] == 1:
                # Every earlier temporal tap reads zero padding: the conv is the last kernel slice in 2-D.
                y = F.conv2d(x[:, :, 0], self.weight[:, :, -1], self.bias, self.stride[1:], self.spad)
                return y.unsqueeze(2)
            if kt == 1:
                return F.conv3d(x, self.weight, self.bias, self.stride, (0, *self.spad))
        tpad = self.tpad
        if cache is not None and tpad > 0:
            x = torch.cat([cache.to(x.device), x], dim=2)
            tpad -= cache.shape[2]
        ph, pw = self.spad
        return super().forward(F.pad(x, (pw, pw, ph, ph, tpad, 0)))


class RMSNorm(nn.Module):
    """L2-normalise over channels, times sqrt(dim) and a learned gain (normalised in float32 for half inputs)."""

    def __init__(self, dim: int, images: bool = True):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones((dim, 1, 1) if images else (dim, 1, 1, 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = x.dtype in (torch.float16, torch.bfloat16)
        return F.normalize(x.float() if half else x, dim=1).to(x.dtype) * self.scale * self.gamma


class Upsample2x(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x.float(), scale_factor=2.0, mode="nearest-exact").type_as(x)


class FeatCache:
    """The per-chunk state of a causal pass: one slot per cached call, in call order (`i` restarts every chunk)."""

    def __init__(self):
        self.slots: list[Any] = []
        self.i = 0

    def start(self) -> None:
        """Rewind to the first slot (before each chunk; `tiling.CausalState`)."""
        self.i = 0

    def get(self) -> Any:
        if self.i == len(self.slots):
            self.slots.append(None)
        return self.slots[self.i]

    def put(self, value: Any) -> None:
        self.slots[self.i] = value
        self.i += 1


def _cached(conv: CausalConv3d, x: torch.Tensor, cache: FeatCache | None) -> torch.Tensor:
    if cache is None:
        return conv(x)
    prev = cache.get()
    keep = x[:, :, -CACHE_T:].clone()
    if keep.shape[2] < CACHE_T and prev is not None:
        keep = torch.cat([prev[:, :, -1:].to(keep.device), keep], dim=2)
    out = conv(x, prev)
    cache.put(keep)
    return out


def _conv3(cin: int, cout: int, kt: int) -> CausalConv3d:
    return CausalConv3d(cin, cout, (kt, 3, 3), padding=(kt // 2, 1, 1))


class ResidualBlock(nn.Module):
    def __init__(self, cin: int, cout: int, kt: int):
        super().__init__()
        self.residual = nn.Sequential(RMSNorm(cin, images=False), nn.SiLU(), _conv3(cin, cout, kt),
                                      RMSNorm(cout, images=False), nn.SiLU(), nn.Dropout(0.0), _conv3(cout, cout, kt))
        self.shortcut = CausalConv3d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor, cache: FeatCache | None = None) -> torch.Tensor:
        h = self.shortcut(x)
        for layer in self.residual:
            x = _cached(layer, x, cache) if isinstance(layer, CausalConv3d) else layer(x)
        return x + h


class AttentionBlock(nn.Module):
    """Single-head self-attention over each frame's positions."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor, cache: FeatCache | None = None) -> torch.Tensor:
        b, c, t, h, w = x.shape
        y = self.norm(x.transpose(1, 2).reshape(b * t, c, h, w))
        qkv = self.to_qkv(y).reshape(b * t, 1, c * 3, h * w).transpose(2, 3).contiguous()
        q, k, v = qkv.chunk(3, dim=-1)
        y = attention(q, k, v).squeeze(1).transpose(1, 2).reshape(b * t, c, h, w)
        return self.proj(y).view(b, t, c, h, w).transpose(1, 2) + x


class Resample(nn.Module):
    """Spatial x2 up / down per frame, with a causal temporal x2 for the 3-D modes."""

    def __init__(self, dim: int, mode: str, kt: int, out_dim: int | None = None):
        super().__init__()
        self.mode = mode
        if mode.startswith("up"):
            self.resample = nn.Sequential(Upsample2x(), nn.Conv2d(dim, out_dim or dim // 2, 3, padding=1))
            if mode == "up3d":
                self.time_conv = CausalConv3d(dim, dim * 2, (kt, 1, 1), padding=(kt // 2, 0, 0))
        else:
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=2))
            if mode == "down3d":
                self.time_conv = CausalConv3d(dim, dim, (kt, 1, 1), stride=(2, 1, 1) if kt > 1 else 1)

    def forward(self, x: torch.Tensor, cache: FeatCache | None = None) -> torch.Tensor:
        b, c, t, h, w = x.shape
        if self.mode == "up3d" and cache is not None:
            prev = cache.get()
            if prev is None:
                cache.put("first")  # the first chunk keeps its frame count
            else:
                keep = x[:, :, -CACHE_T:].clone()
                if keep.shape[2] < CACHE_T:
                    first = torch.zeros_like(keep) if isinstance(prev, str) else prev[:, :, -1:].to(keep.device)
                    keep = torch.cat([first, keep], dim=2)
                x = self.time_conv(x) if isinstance(prev, str) else self.time_conv(x, prev)
                cache.put(keep)
                x = x.reshape(b, 2, c, t, h, w)
                x = torch.stack((x[:, 0], x[:, 1]), 3).reshape(b, c, t * 2, h, w)
        t = x.shape[2]
        y = self.resample(x.transpose(1, 2).reshape(b * t, c, h, w))
        x = y.view(b, t, *y.shape[1:]).transpose(1, 2)
        if self.mode == "down3d" and cache is not None:
            prev = cache.get()
            if prev is None:
                cache.put(x[:, :, -1:].clone())
            else:
                keep = x[:, :, -1:].clone()
                x = self.time_conv(torch.cat([prev.to(x.device), x], dim=2))
                cache.put(keep)
        return x


class AvgDown3D(nn.Module):
    """Parameter-free shortcut: fold time / space blocks into channels and average groups down to `cout`."""

    def __init__(self, cin: int, cout: int, ft: int, fs: int):
        super().__init__()
        self.cout, self.ft, self.fs = cout, ft, fs
        self.group = cin * ft * fs * fs // cout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ft, fs = self.ft, self.fs
        x = F.pad(x, (0, 0, 0, 0, (ft - x.shape[2] % ft) % ft, 0))
        b, c, t, h, w = x.shape
        x = x.view(b, c, t // ft, ft, h // fs, fs, w // fs, fs).permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        return x.view(b, self.cout, self.group, t // ft, h // fs, w // fs).mean(dim=2)


class DupUp3D(nn.Module):
    """Parameter-free shortcut: repeat channels and unfold them into time / space blocks."""

    def __init__(self, cin: int, cout: int, ft: int, fs: int):
        super().__init__()
        self.cout, self.ft, self.fs = cout, ft, fs
        self.repeats = cout * ft * fs * fs // cin

    def forward(self, x: torch.Tensor, first_chunk: bool = False) -> torch.Tensor:
        ft, fs = self.ft, self.fs
        x = x.repeat_interleave(self.repeats, dim=1)
        b, _, t, h, w = x.shape
        x = x.view(b, self.cout, ft, fs, fs, t, h, w).permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(b, self.cout, t * ft, h * fs, w * fs)
        return x[:, :, ft - 1:] if first_chunk else x


class DownLevel(nn.Module):
    def __init__(self, cin: int, cout: int, blocks: int, tdown: bool, down: bool, kt: int):
        super().__init__()
        self.avg_shortcut = AvgDown3D(cin, cout, 2 if tdown else 1, 2 if down else 1)
        layers: list[nn.Module] = [ResidualBlock(cin if j == 0 else cout, cout, kt) for j in range(blocks)]
        if down:
            layers.append(Resample(cout, "down3d" if tdown else "down2d", kt))
        self.downsamples = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, cache: FeatCache | None = None) -> torch.Tensor:
        y = x
        for layer in self.downsamples:
            y = layer(y, cache)
        return y + self.avg_shortcut(x)


class UpLevel(nn.Module):
    def __init__(self, cin: int, cout: int, blocks: int, tup: bool, up: bool, kt: int):
        super().__init__()
        self.avg_shortcut = DupUp3D(cin, cout, 2 if tup else 1, 2) if up else None
        layers: list[nn.Module] = [ResidualBlock(cin if j == 0 else cout, cout, kt) for j in range(blocks + 1)]
        if up:
            layers.append(Resample(cout, "up3d" if tup else "up2d", kt, out_dim=cout))
        self.upsamples = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, cache: FeatCache | None = None, first_chunk: bool = False) -> torch.Tensor:
        y = x
        for layer in self.upsamples:
            y = layer(y, cache)
        return y if self.avg_shortcut is None else y + self.avg_shortcut(x, first_chunk)


# --- architecture -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WanVaeConfig:
    z_dim: int
    enc_dim: int  # encoder base width (0 without an encoder)
    dec_dim: int  # decoder base width
    dim_mult: tuple[int, ...]
    num_res_blocks: int
    temporal_down: tuple[bool, ...]  # per encoder level that downsamples
    in_channels: int
    out_channels: int
    kt: int  # temporal kernel size: 3 (causal 3-D) or 1 (frame-wise)
    residual: bool  # levels with average-down / duplicate-up shortcuts (Qwen-Image 2.1, Wan 2.2)
    has_encoder: bool
    patch: int = 1  # pixel-unshuffle factor around the network (Wan 2.2: 2; in/out_channels count the folded channels)

    @property
    def spatial(self) -> int:
        return 2 ** (len(self.dim_mult) - 1) * self.patch

    @property
    def image_channels(self) -> int:
        return self.in_channels // (self.patch * self.patch)

    @property
    def temporal(self) -> int:
        return 2 ** sum(self.temporal_down)

    @property
    def frames(self) -> bool:
        """Whether clips (more than one frame) are supported: frame-wise kernels are a still-image VAE."""
        return self.kt > 1


_RES = re.compile(r"^decoder\.upsamples\.(\d+)\.(?:upsamples\.(\d+)\.)?(residual\.6|resample\.1|time_conv)\.weight$")


def _decoder_levels(shapes: Mapping[str, tuple[int, ...]], residual: bool) -> list[tuple[list[int], bool | None]]:
    """[(residual block widths, whether the level's resample is temporal, or None without one)] in decoder order. In
    the flat layout a level ends at its resample; in the residual layout each `upsamples.<level>` is one level."""
    entries: dict[tuple[int, int], dict[str, tuple[int, ...]]] = {}
    for key, shape in shapes.items():
        m = _RES.match(key)
        if m and (m[2] is not None) == residual:
            entries.setdefault((int(m[1]), int(m[2] or 0)), {})[m[3]] = shape
    groups: list[list[dict[str, tuple[int, ...]]]] = []
    outer_of = None
    for (outer, _inner), parts in sorted(entries.items()):
        if residual:
            if outer != outer_of:
                groups.append([])
                outer_of = outer
        elif not groups or "resample.1" in groups[-1][-1]:
            groups.append([])
        groups[-1].append(parts)
    levels: list[tuple[list[int], bool | None]] = []
    for group in groups:
        resample = [p for p in group if "resample.1" in p]
        levels.append(([p["residual.6"][0] for p in group if "residual.6" in p], ("time_conv" in resample[0]) if resample else None))
    return levels


def config_from_shapes(shapes: Mapping[str, tuple[int, ...]]) -> WanVaeConfig | None:
    """The architecture of a Wan-layout VAE from its tensor shapes (prefix stripped); None when the keys are not that
    layout. Raises ValueError for a Wan-layout file this code does not run."""
    conv = shapes.get("decoder.conv1.weight")
    head = shapes.get("decoder.head.2.weight")
    if conv is None or head is None or len(conv) != 5 or "conv2.weight" not in shapes:
        return None
    z = int(conv[1])
    residual = any(k.startswith("decoder.upsamples.0.upsamples.") for k in shapes)
    levels = _decoder_levels(shapes, residual)
    dec_dim = int(head[1])
    if not levels or any(not w for w, _ in levels) or levels[-1][1] is not None or any(t is None for _, t in levels[:-1]):
        raise ValueError("Wan-layout VAE with an unexpected decoder block layout")
    blocks = {len(w) for w, _ in levels}
    if len(blocks) != 1:
        raise ValueError("Wan-layout VAE with uneven decoder levels")
    mult = tuple(w[-1] // dec_dim for w, _ in reversed(levels))
    enc = shapes.get("encoder.conv1.weight")
    in_channels = int(enc[1]) if enc is not None else int(head[0])
    if z not in NORMS:
        raise ValueError(f"Wan-layout VAE with {z} latent channels: no latent statistics are known for it")
    patch = next((p for p in (1, 2) if in_channels % (p * p) == 0 and in_channels // (p * p) in (3, 4)), None)
    if in_channels != int(head[0]) or patch is None:
        raise ValueError(f"Wan-layout VAE with {in_channels} input and {head[0]} output channels (not RGB / RGBA, plain or 2x2 folded)")
    return WanVaeConfig(
        z_dim=z, enc_dim=int(enc[0]) if enc is not None else 0, dec_dim=dec_dim, dim_mult=mult,
        num_res_blocks=blocks.pop() - 1, temporal_down=tuple(bool(t) for _, t in reversed(levels[:-1])),
        in_channels=in_channels, out_channels=int(head[0]), kt=int(conv[2]), residual=residual,
        has_encoder=enc is not None and "conv1.weight" in shapes, patch=patch,
    )


def patchify(x: torch.Tensor, p: int) -> torch.Tensor:
    """`[B, C, F, H, W]` -> `[B, C * p * p, F, H / p, W / p]`, channel = c * p * p + column offset * p + row offset."""
    if p == 1:
        return x
    b, c, f, h, w = x.shape
    x = x.view(b, c, f, h // p, p, w // p, p).permute(0, 1, 6, 4, 2, 3, 5)
    return x.reshape(b, c * p * p, f, h // p, w // p)


def unpatchify(x: torch.Tensor, p: int) -> torch.Tensor:
    """The inverse of `patchify`."""
    if p == 1:
        return x
    b, c, f, h, w = x.shape
    x = x.view(b, c // (p * p), p, p, f, h, w).permute(0, 1, 4, 5, 3, 6, 2)
    return x.reshape(b, c // (p * p), f, h * p, w * p)


class Encoder(nn.Module):
    def __init__(self, cfg: WanVaeConfig):
        super().__init__()
        kt, last = cfg.kt, len(cfg.dim_mult) - 1
        dims = [cfg.enc_dim * u for u in (1, *cfg.dim_mult)]
        self.conv1 = _conv3(cfg.in_channels, dims[0], kt)
        layers: list[nn.Module] = []
        for i, (cin, cout) in enumerate(zip(dims[:-1], dims[1:])):
            tdown = cfg.temporal_down[i] if i < last else False
            if cfg.residual:
                layers.append(DownLevel(cin, cout, cfg.num_res_blocks, tdown, i < last, kt))
                continue
            for _ in range(cfg.num_res_blocks):
                layers.append(ResidualBlock(cin, cout, kt))
                cin = cout
            if i < last:
                layers.append(Resample(cout, "down3d" if tdown else "down2d", kt))
        self.downsamples = nn.Sequential(*layers)
        top = dims[-1]
        self.middle = nn.Sequential(ResidualBlock(top, top, kt), AttentionBlock(top), ResidualBlock(top, top, kt))
        self.head = nn.Sequential(RMSNorm(top, images=False), nn.SiLU(), _conv3(top, cfg.z_dim * 2, kt))

    def forward(self, x: torch.Tensor, cache: FeatCache | None = None) -> torch.Tensor:
        x = _cached(self.conv1, x, cache)
        for layer in (*self.downsamples, *self.middle):
            x = layer(x, cache)
        return _cached(self.head[2], self.head[1](self.head[0](x)), cache)


class Decoder(nn.Module):
    def __init__(self, cfg: WanVaeConfig):
        super().__init__()
        kt, mult, last = cfg.kt, cfg.dim_mult, len(cfg.dim_mult) - 1
        dims = [cfg.dec_dim * u for u in (mult[-1], *mult[::-1])]
        tup = cfg.temporal_down[::-1]
        self.conv1 = _conv3(cfg.z_dim, dims[0], kt)
        self.middle = nn.Sequential(ResidualBlock(dims[0], dims[0], kt), AttentionBlock(dims[0]),
                                    ResidualBlock(dims[0], dims[0], kt))
        layers: list[nn.Module] = []
        for i, (cin, cout) in enumerate(zip(dims[:-1], dims[1:])):
            up = i < last
            t_up = bool(tup[i]) if up else False
            if cfg.residual:
                layers.append(UpLevel(cin, cout, cfg.num_res_blocks, t_up, up, kt))
                continue
            if i > 0:
                cin //= 2  # the previous level's resample halved the width
            for _ in range(cfg.num_res_blocks + 1):
                layers.append(ResidualBlock(cin, cout, kt))
                cin = cout
            if up:
                layers.append(Resample(cout, "up3d" if t_up else "up2d", kt))
        self.upsamples = nn.Sequential(*layers)
        self.head = nn.Sequential(RMSNorm(dims[-1], images=False), nn.SiLU(), _conv3(dims[-1], cfg.out_channels, kt))

    def forward(self, x: torch.Tensor, cache: FeatCache | None = None, first_chunk: bool = False) -> torch.Tensor:
        x = _cached(self.conv1, x, cache)
        for layer in self.middle:
            x = layer(x, cache)
        for layer in self.upsamples:
            x = layer(x, cache, first_chunk) if isinstance(layer, UpLevel) else layer(x, cache)
        return _cached(self.head[2], self.head[1](self.head[0](x)), cache)


class WanVAE(nn.Module):
    """`conv1` / `conv2` are the 1x1x1 convolutions on the encoder's moments and before the decoder."""

    def __init__(self, cfg: WanVaeConfig):
        super().__init__()
        self.config = cfg
        z = cfg.z_dim
        self.encoder = Encoder(cfg) if cfg.has_encoder else None
        self.conv1 = CausalConv3d(z * 2, z * 2, 1) if cfg.has_encoder else None
        self.decoder = Decoder(cfg)
        self.conv2 = CausalConv3d(z, z, 1)

    def encode_chunk(self, x: torch.Tensor, cache: FeatCache | None = None) -> torch.Tensor:
        """One causal chunk `[1, C, f, H, W]` in -1..1 (f = 1 first, then a multiple of `temporal`) -> its latent mean."""
        h = self.encoder(patchify(x, self.config.patch), cache)
        return self.conv1(h)[:, : self.config.z_dim]

    def decode_chunk(self, z: torch.Tensor, cache: FeatCache | None = None, first: bool = True) -> torch.Tensor:
        """One causal chunk of latent frames (one alone first) -> its frames in -1..1 (1, then `temporal` per latent frame)."""
        x = self.decoder(self.conv2(z), cache, first_chunk=first)
        return unpatchify(x, self.config.patch).clamp_(-1.0, 1.0)

    def encode_frames(self, x: torch.Tensor, check: Callable[[], None] | None = None) -> torch.Tensor:
        """`[1, C, F, H, W]` in -1..1 (F = 1 + k * temporal) -> the latent mean `[1, z, 1 + k, h, w]`, untiled, on the device."""
        cache = FeatCache() if x.shape[2] > 1 else None
        chunks = tiling.causal_chunks(x.shape[2], self.config.temporal)
        return torch.cat([z for _a, _b, z in tiling.causal_run(lambda a, b: self.encode_chunk(x[:, :, a:b], cache), cache, chunks,
                                                              check=check)], dim=2)

    def decode_frames(self, z: torch.Tensor, check: Callable[[], None] | None = None) -> torch.Tensor:
        """`[1, z, T, h, w]` -> `[1, C, 1 + (T - 1) * temporal, H, W]` in -1..1, untiled, one latent frame at a time."""
        cache = FeatCache() if z.shape[2] > 1 else None
        chunks = tiling.causal_chunks(z.shape[2], 1)
        return torch.cat([x for _a, _b, x in tiling.causal_run(lambda a, b: self.decode_chunk(z[:, :, a:b], cache, a == 0), cache,
                                                              chunks, check=check)], dim=2)


def build(state: Mapping[str, torch.Tensor], *, device: str | torch.device, dtype: torch.dtype) -> WanVAE:
    """A WanVAE from original-layout tensors (prefix stripped); every key must be used and every weight present."""
    from graft_core.loading.meta import assign_weights, empty_module

    cfg = config_from_shapes({k: tuple(v.shape) for k, v in state.items()})
    if cfg is None:
        raise ValueError("not a Wan-layout VAE (no decoder.conv1 / decoder.head / conv2 tensors)")
    module = empty_module(lambda: WanVAE(cfg))
    assign_weights(module, state, device=device, dtype=dtype)
    return module.eval().requires_grad_(False)


@g.model_loader(LOADER)
def load_wan_vae(descriptor: dict[str, Any]) -> nn.Module:
    from graft_core.family.descriptor import torch_dtype
    from graft_core.loading.state_dict import open_state_dict, select_prefix

    state = select_prefix(open_state_dict(descriptor["path"]), PREFIXES)
    return build(state, device="cpu", dtype=torch_dtype(descriptor["dtype"]))


# --- registry entry points ----------------------------------------------------------------------------------------

# variant -> (arch, label): the file's own arch; families sharing the VAE bind it through LoadVAE's family input.
VARIANTS = {
    "wan21": ("qwen_image", "Wan 2.1 / Qwen-Image VAE"),
    "qwen_image_layered": ("qwen_image.layered", "Qwen-Image-Layered RGBA VAE"),
    "qwen21": ("qwen_image21", "Qwen-Image 2.1 RGBA VAE"),
    "wan22": ("wan22", "Wan 2.2 VAE"),
}
# registry id -> the variants it claims
REGISTERED = {"wan21": ("wan21", "qwen_image_layered"), "qwen21": ("qwen21",), "wan22": ("wan22",)}


def variant_of(cfg: WanVaeConfig) -> str:
    if cfg.patch > 1:
        return "wan22"
    if cfg.residual:
        return "qwen21"
    return "qwen_image_layered" if cfg.in_channels == 4 else "wan21"


def detect_fields(shapes: Mapping[str, tuple[int, ...]], *, vae: str) -> dict[str, Any] | None:
    cfg = config_from_shapes(shapes)
    if cfg is None or variant_of(cfg) not in REGISTERED[vae]:
        return None
    variant = variant_of(cfg)
    arch, label = VARIANTS[variant]
    return {"arch": arch, "variant": variant, "latent_channels": cfg.z_dim, "image_channels": cfg.image_channels,
            "spatial": cfg.spatial, "can_encode": cfg.has_encoder,
            "label": label + ("" if cfg.has_encoder else ", decoder only")}


def _norm(module: WanVAE, device, dtype=torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    mean, std = NORMS[module.config.z_dim]
    shape = (1, len(mean), 1, 1, 1)
    return torch.tensor(mean, device=device, dtype=dtype).view(shape), torch.tensor(std, device=device, dtype=dtype).view(shape)


def _compute(module: nn.Module) -> tuple[torch.device, torch.dtype]:
    return g.module_device(module), next(module.decoder.parameters()).dtype


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _empty_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _cost(cfg: WanVaeConfig, *, decode: bool, frames: int, cached: bool, height: int, width: int, itemsize: int) -> int:
    """Estimated peak bytes of one chunk of `frames` output (decode) / input (encode) frames at `height` x `width` pixels."""
    pos = (height // cfg.patch) * (width // cfg.patch)
    top = (cfg.dec_dim if decode else cfg.enc_dim) * cfg.dim_mult[0]
    convs = 2 * (cfg.num_res_blocks + (1 if decode else 0)) + 1 if cached and cfg.kt > 1 else 0
    patched = decode and cfg.patch > 1
    act = ACT_ENCODE if not decode else ACT_DECODE_PATCHED if patched else ACT_DECODE
    factor = act * frames + (CACHE_SHARE_PATCHED if patched else CACHE_SHARE) * CACHE_T * convs
    return int(pos * top * itemsize * factor)


def workspace(shape: tuple[int, ...], module: WanVAE | None = None) -> int:
    """Bytes an untiled decode of a latent needs in its shortest chunks, with the slack `device_budget` takes off: models that
    are not in use make room for it. At most `WORKSPACE_SHARE` of the card, where the decode goes on in tiles."""
    if module is None:
        return 0
    cfg, (_device, dtype) = module.config, _compute(module)
    clip = len(shape) == 5 and shape[2] > 1
    need = _cost(cfg, decode=True, frames=cfg.temporal if clip else 1, cached=clip, height=shape[-2] * cfg.spatial,
                 width=shape[-1] * cfg.spatial, itemsize=dtype.itemsize)
    need = tiling.room_for(need)
    if torch.cuda.is_available():
        need = min(need, int(torch.cuda.get_device_properties(0).total_memory * WORKSPACE_SHARE))
    return need


def _plan(module: WanVAE, *, decode: bool, frames: int, height: int, width: int, tile, overlap: int,
          memory_mode: str | None, chunk: int | None = None) -> tiling.TilePlan:
    """Chunk length (one latent frame unless `chunk` asks for more) and spatial tile for one item: `frames` latent frames (decode) / pixel frames (encode), a latent of
    `height` x `width`; `tile` / `overlap` in pixels (a requested tile caps the tile side)."""
    cfg, (device, dtype) = module.config, _compute(module)
    s, t = cfg.spatial, cfg.temporal
    clip = frames > 1
    if decode:
        steps = (int(chunk) if chunk and clip else 1,)
        def cost(st, th, tw):
            return _cost(cfg, decode=True, frames=st * t if clip else 1, cached=clip, height=th * s, width=tw * s,
                         itemsize=dtype.itemsize)
    else:
        steps = ((int(chunk) if chunk else 1) * t if clip else 1,)
        def cost(st, th, tw):
            return _cost(cfg, decode=False, frames=st if clip else 1, cached=clip, height=th * s, width=tw * s,
                         itemsize=dtype.itemsize)
    ov = max(0, int(overlap)) // s if tile else max(2, 64 // s)
    return tiling.plan_tiles(height=height, width=width, cost=cost, budget=tiling.device_budget(device, memory_mode),
                             steps=steps, tile=max(1, int(tile) // s) if tile else None, overlap=ov,
                             min_tile=max(4, 256 // s), grow=max(1, 64 // s))


def _run(item: Callable[[tiling.TilePlan], None], plan: tiling.TilePlan, device: torch.device, what: str) -> tiling.TilePlan:
    """Run `item(plan)`; on running out of memory retry with the next smaller plan. The retry happens after the except
    block, so the failed attempt's tensors are freed with its traceback first."""
    while True:
        try:
            item(plan)
            return plan
        except torch.OutOfMemoryError:
            pass
        smaller = plan.smaller()
        if smaller is None:
            raise torch.OutOfMemoryError(f"VAE {what} ran out of memory even in {plan.tile_w}x{plan.tile_h} latent tiles "
                                         f"with {plan.step}-frame chunks")
        _empty_cache(device)
        log.warning("VAE %s ran out of memory: retrying with %d-frame chunks in %dx%d latent tiles", what, smaller.step,
                    smaller.tile_w, smaller.tile_h)
        plan = smaller


def _describe(plan: tiling.TilePlan, budget_known: bool) -> str:
    tiles = f"{plan.tile_w}x{plan.tile_h} latent tiles, overlap {plan.overlap}" if plan.tiled else "untiled"
    est = f", estimate {plan.estimate / 1e9:.2f} GB" if budget_known and plan.estimate else ""
    return f"{tiles}, {plan.step}-frame chunks{est}"


def _match_channels(x: torch.Tensor, want: int) -> torch.Tensor:
    """3 -> 4 channels adds an opaque alpha; 4 -> 3 drops it."""
    have = x.shape[1]
    if have == want:
        return x
    if have == 3 and want == 4:
        return torch.cat([x, torch.ones_like(x[:, :1])], dim=1)
    if have == 4 and want == 3:
        return x[:, :3]
    raise ValueError(f"this VAE takes {want}-channel images, got {have} channels")


@torch.inference_mode()
def encode(module: WanVAE, pixels: torch.Tensor, *, tile=None, overlap=0, check=None, memory_mode=None, chunk=None) -> torch.Tensor:
    """Images `[B, C, H, W]` or clips `[B, C, F, H, W]` in 0..1 (C = 3, or 4 with alpha) -> model-space latents
    `(z - mean) / std`, float32 on CPU, 4-D for images and 5-D for clips. Sides are cropped to the VAE's multiple and
    a clip to 1 + k * temporal frames; the latent is the distribution mean, so encoding is deterministic. The pixels
    stay where they are and each chunk moves to the device just in time; `tile` / `overlap` (pixels) cap the spatial
    tile, `memory_mode` sets the share of free memory the estimate may plan for; `chunk` fixes the chunk length (latent
    frames per chunk after the first, i.e. `chunk` x temporal pixel frames; None: one)."""
    if module.encoder is None:
        raise g.UserError("vae.no_encoder: this VAE file has no encoder (a decoder-only VAE decodes only)")
    cfg, (device, dtype) = module.config, _compute(module)
    clip = pixels.dim() == 5
    frames = pixels.shape[2] if clip else 1
    if frames > 1 and not cfg.frames:
        raise g.UserError(f"this VAE ({VARIANTS[variant_of(cfg)][1]}) encodes still images only, got {frames} frames")
    keep = 1 + (frames - 1) // cfg.temporal * cfg.temporal
    if keep != frames:
        log.info("clip of %d frames cropped to %d (1 + k * %d)", frames, keep, cfg.temporal)
    s = cfg.spatial
    h, w = pixels.shape[-2] // s * s, pixels.shape[-1] // s * s
    if h < s or w < s:
        raise g.UserError(f"the image ({pixels.shape[-1]}x{pixels.shape[-2]}) is smaller than the VAE's {s}-pixel step")
    mean, std = _norm(module, device)
    plan = _plan(module, decode=False, frames=keep, height=h // s, width=w // s, tile=tile, overlap=overlap,
                 memory_mode=memory_mode, chunk=chunk)
    out = torch.empty(pixels.shape[0], cfg.z_dim, 1 + (keep - 1) // cfg.temporal, h // s, w // s)
    started = time.perf_counter()

    def item(i: int, plan: tiling.TilePlan) -> None:
        x = pixels[i:i + 1] if clip else pixels[i:i + 1].unsqueeze(2)
        x = x[:, :, :keep, :h, :w]
        grid = tiling.tiles(h // s, w // s, plan.tile_h, plan.tile_w, plan.overlap)
        canvas = tiling.Canvas(out[i], blend=len(grid) > 1)
        chunks = tiling.causal_chunks(keep, plan.step)
        for tl in grid:
            weight = tiling.tile_weight(tl) if len(grid) > 1 else None
            if weight is not None:
                canvas.add_weight(tl.y0, tl.x0, weight)
            cache = FeatCache() if keep > 1 else None

            def step(a: int, b: int, tl=tl, cache=cache) -> torch.Tensor:
                xc = x[:, :, a:b, tl.y0 * s:tl.y1 * s, tl.x0 * s:tl.x1 * s].to(device, non_blocking=True)
                xc = _match_channels(xc, cfg.image_channels).to(dtype) * 2.0 - 1.0
                return (module.encode_chunk(xc, cache).float() - mean) / std

            for a, _b, z in tiling.causal_run(step, cache, chunks, check=check):
                canvas.put(z[0], 0 if a == 0 else 1 + (a - 1) // cfg.temporal, tl.y0, tl.x0, weight)
        canvas.finish()

    for i in range(pixels.shape[0]):
        if check is not None:
            check()
        plan = _run(lambda p, i=i: item(i, p), plan, device, "encode")
    _sync(device)
    log.info("VAE encode %dx%d x%d in %.3f s (%s; single-frame fast path %s)", w, h, pixels.shape[0] * keep,
             time.perf_counter() - started, _describe(plan, device.type == "cuda"), "on" if fast_frame() else "off")
    return out if clip else out[:, :, 0]


@torch.inference_mode()
def decode_all(module: WanVAE, samples: torch.Tensor, *, tile=None, overlap=0, check=None, memory_mode=None, chunk=None) -> torch.Tensor:
    """Model-space latents `[B, z, h, w]` / `[B, z, T, h, w]` -> every channel the VAE decodes (RGB, or RGBA) in 0..1,
    `[B, C, H, W]` / `[B, C, F, H, W]` float32 on CPU, written chunk by chunk into one preallocated output (see
    `encode` for `tile`, `overlap` and `memory_mode`)."""
    cfg, (device, dtype) = module.config, _compute(module)
    clip = samples.dim() == 5
    if clip and samples.shape[2] > 1 and not cfg.frames:
        raise g.UserError(f"this VAE ({VARIANTS[variant_of(cfg)][1]}) decodes still images only")
    if samples.shape[1] != cfg.z_dim:
        raise g.UserError(f"this VAE works on {cfg.z_dim}-channel latents, the latent has {samples.shape[1]}")
    z_all = samples if clip else samples.unsqueeze(2)
    b, _, t, lh, lw = z_all.shape
    s = cfg.spatial
    mean, std = _norm(module, device)
    plan = _plan(module, decode=True, frames=t, height=lh, width=lw, tile=tile, overlap=overlap, memory_mode=memory_mode, chunk=chunk)
    out = torch.empty(b, cfg.image_channels, 1 + (t - 1) * cfg.temporal, lh * s, lw * s)
    started = time.perf_counter()

    def item(i: int, plan: tiling.TilePlan) -> None:
        z = z_all[i:i + 1]
        grid = tiling.tiles(lh, lw, plan.tile_h, plan.tile_w, plan.overlap)
        canvas = tiling.Canvas(out[i], blend=len(grid) > 1)
        chunks = tiling.causal_chunks(t, plan.step)
        for tl in grid:
            weight = tiling.tile_weight(tl, s) if len(grid) > 1 else None
            if weight is not None:
                canvas.add_weight(tl.y0 * s, tl.x0 * s, weight)
            cache = FeatCache() if t > 1 else None

            def step(a: int, b: int, tl=tl, cache=cache) -> torch.Tensor:
                zc = z[:, :, a:b, tl.y0:tl.y1, tl.x0:tl.x1].to(device, torch.float32, non_blocking=True)
                return module.decode_chunk((zc * std + mean).to(dtype), cache, first=a == 0)

            for a, _b, x in tiling.causal_run(step, cache, chunks, check=check):
                canvas.put(x[0], 0 if a == 0 else 1 + (a - 1) * cfg.temporal, tl.y0 * s, tl.x0 * s, weight)
        canvas.finish()

    for i in range(b):
        plan = _run(lambda p, i=i: item(i, p), plan, device, "decode")
    out.add_(1.0).mul_(0.5)  # -1..1 -> 0..1 in place (every chunk is already clamped)
    _sync(device)
    log.info("VAE decode %dx%d x%d in %.3f s (%s; single-frame fast path %s)", out.shape[-1], out.shape[-2],
             out.shape[0] * out.shape[2], time.perf_counter() - started, _describe(plan, device.type == "cuda"),
             "on" if fast_frame() else "off")
    return out if clip else out[:, :, 0]


def decode(module: WanVAE, samples: torch.Tensor, *, tile=None, overlap=0, check=None, memory_mode=None, chunk=None) -> torch.Tensor:
    """As `decode_all`, RGB only (an RGBA VAE's alpha is dropped; VAEDecodeAlpha keeps it)."""
    images = decode_all(module, samples, tile=tile, overlap=overlap, check=check, memory_mode=memory_mode, chunk=chunk)
    return images[:, :3]


def layout(arch: str):
    return None  # the family's layout


def _register() -> None:
    from graft_core.components.vae.registry import register_vae

    for vae in REGISTERED:
        register_vae(vae, detect=lambda shapes, vae=vae: detect_fields(shapes, vae=vae), load=LOADER, encode=encode,
                     decode=decode, layout=layout, workspace=workspace)


_register()
