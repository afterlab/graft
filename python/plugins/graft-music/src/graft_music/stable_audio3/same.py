"""SAME, the Stable Audio 3 autoencoder: patched stereo waveform (patch 256) -> transformer resampling blocks -> 256-channel
latents at 4096x (10.77 Hz at 44.1 kHz), and back. Small (SAME-S, chunked attention) and large (SAME-L, sliding-window attention).

Re-expressed from Stability-AI/stable-audio-3 (MIT, `models/autoencoders.py`, `bottleneck.py`, `pretransforms.py`). Tensor names
are the file's (`encoder.layers.*`, `decoder.layers.*`, `bottleneck.*`); weight-normalised mappings are folded at load.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_music.stable_audio3.blocks import TransformerBlock

PATCH = 256
RATIO = 4096  # samples per latent
SAMPLE_RATE = 44100
CHANNELS = 256


def _pad_to(x: torch.Tensor, size: int, dim: int) -> torch.Tensor:
    pad = (size - x.shape[dim] % size) % size
    if pad:
        shape = list(x.shape)
        shape[dim] = pad
        x = torch.cat([x, x.new_zeros(shape)], dim=dim)
    return x


class Resampling(nn.Module):
    """One encoder / decoder stage: a 1x1 (or 3-wide) mapping between widths, a stack of transformer blocks over groups of
    `stride` positions plus one learned token, and the pick of that token (encoder) or the `stride` new tokens (decoder)."""

    def __init__(self, c_in: int, c_out: int, stride: int, kind: str, depth: int, dim_heads: int = 64, chunk_size: int = 32,
                 window: list[int] | None = None, midpoint_shift: bool = False, mask_noise: float = 0.0, sine_blocks: int = 0,
                 mapping_kernel: int = 1, ff_mult: float = 3, differential: bool = True, dyt: bool = True) -> None:
        super().__init__()
        self.kind, self.stride, self.depth = kind, stride, depth
        self.chunk_size, self.midpoint_shift, self.mask_noise = chunk_size, midpoint_shift, mask_noise
        dim = c_out if kind == "encoder" else c_in
        self.dim = dim
        self.mapping = nn.Conv1d(c_in, c_out, mapping_kernel, padding="same", bias=True) if c_in != c_out else nn.Identity()
        self.window = [w * (stride + 1) for w in window] if window else None
        self.new_tokens = nn.Parameter(torch.zeros(1, 1, dim))
        self.transformers = nn.ModuleList([
            TransformerBlock(dim, dim_heads, norm="dyt" if dyt else "rms", differential=differential, qk_norm="dyt" if dyt else "rms",
                             qk_eps=1e-3, norm_eps=1e-3, ff_mult=ff_mult, sine=(depth - i) < sine_blocks, rope=True)
            for i in range(depth)])

    def forward(self, x: torch.Tensor, noise: torch.Generator | None = None) -> torch.Tensor:
        b = x.shape[0]
        enc = self.kind == "encoder"
        in_seg, out_seg = (self.stride, 1) if enc else (1, self.stride)
        sub = self.stride + 1
        if enc:
            x = _pad_to(x, self.chunk_size if self.window is None else in_seg, -1)
            x = self.mapping(x)
        x = x.transpose(1, 2)  # [b, n, d]
        if not enc:
            x = _pad_to(x, self.chunk_size // self.stride if self.window is None else in_seg, 1)
        x = x.reshape(-1, in_seg, x.shape[-1])  # [(b n), in_seg, d]
        tokens = self.new_tokens.to(x.dtype).expand(x.shape[0], out_seg, -1)
        if self.mask_noise > 0:
            tokens = tokens + torch.randn(tokens.shape, generator=noise, device="cpu", dtype=torch.float32).to(x.device, x.dtype) * self.mask_noise
        x = torch.cat([x, tokens], dim=1).reshape(b, -1, self.dim)  # [b, n * sub, d]
        win = (self.window[0], self.window[1]) if self.window else None
        if win is None:
            chunk = self.chunk_size + self.chunk_size // self.stride  # tokens per attention chunk
            if self.midpoint_shift:
                split, shift = self.depth // 2, chunk // 2
                x = x.reshape(-1, chunk, self.dim)
                for blk in self.transformers[:split]:
                    x = blk(x)
                x = x.reshape(b, -1, self.dim)
                x = torch.cat([x[:, :shift], x, x[:, -shift:]], dim=1).reshape(-1, chunk, self.dim)
                for blk in self.transformers[split:]:
                    x = blk(x)
                x = x.reshape(b, -1, self.dim)[:, shift:-shift]
            else:
                x = x.reshape(-1, chunk, self.dim)
                for blk in self.transformers:
                    x = blk(x)
                x = x.reshape(b, -1, self.dim)
        else:
            for blk in self.transformers:
                x = blk(x, window=win)
        x = x.reshape(-1, sub, self.dim)[:, -out_seg:]
        x = x.reshape(b, -1, self.dim).transpose(1, 2)
        return self.mapping(x) if not enc else x


class Side(nn.Module):
    """Encoder or decoder: `layers` holds the stage and the width projection at the indices the file uses."""

    def __init__(self, kind: str, cfg: dict[str, Any]) -> None:
        super().__init__()
        ch, mult = cfg["channels"] * cfg["c_mults"][0], None
        io, latent = cfg["io_channels"], cfg["latent_dim"]
        stage = dict(stride=cfg["strides"][0], depth=cfg["depth"], dim_heads=cfg["dim_heads"], chunk_size=cfg["chunk_size"],
                     window=cfg.get("window"), midpoint_shift=cfg["midpoint_shift"], mask_noise=cfg["mask_noise"],
                     ff_mult=cfg["ff_mult"], differential=cfg["differential"], dyt=cfg["dyt"])
        if kind == "encoder":
            self.layers = nn.ModuleList([Resampling(io, ch, kind="encoder", mapping_kernel=1, **stage), nn.Identity(),
                                         nn.Linear(ch, latent), nn.Identity()])
        else:
            self.layers = nn.ModuleList([nn.Identity(), nn.Linear(latent, ch), nn.Identity(),
                                         Resampling(ch, io, kind="decoder", sine_blocks=cfg["sine_blocks"],
                                                    mapping_kernel=3 if cfg["conv_mapping"] else 1, **stage)])
        self.kind = kind

    def forward(self, x: torch.Tensor, noise: torch.Generator | None = None) -> torch.Tensor:
        if self.kind == "encoder":
            x = self.layers[0](x, noise)
            return self.layers[2](x.transpose(1, 2)).transpose(1, 2)
        x = self.layers[1](x.transpose(1, 2)).transpose(1, 2)
        return self.layers[3](x, noise)


class SoftNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scaling_factor = nn.Parameter(torch.ones(1, dim, 1))
        self.bias = nn.Parameter(torch.zeros(1, dim, 1))
        self.noise_scaling_factor = nn.Parameter(torch.ones(1, 0, 1))
        self.running_std = nn.Parameter(torch.ones(1))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return (x * self.scaling_factor + self.bias) / self.running_std

    def decode(self, x: torch.Tensor, noise: torch.Generator | None = None) -> torch.Tensor:
        x = x * self.running_std
        n = torch.randn(x.shape, generator=noise, device="cpu", dtype=torch.float32).to(x.device, x.dtype)
        return x + n * self.running_std * 1e-3  # noise_regularize at inference: 1e-3 of the running std


class Same(nn.Module):
    """`encode`: waveform `[B, 2, S]` -> latents `[B, 256, S / 4096]`; `decode`: back (both through the patching)."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = Side("encoder", dict(cfg, mask_noise=cfg["enc_mask_noise"]))
        self.decoder = Side("decoder", dict(cfg, depth=cfg["dec_depth"], mask_noise=cfg["dec_mask_noise"]))
        self.bottleneck = SoftNorm(cfg["latent_dim"])

    @property
    def align(self) -> int:
        """Samples the encoder input is padded to (chunked attention needs whole chunks)."""
        c = self.cfg
        return RATIO * (1 if c.get("window") else max(1, c["chunk_size"] // c["strides"][0]))

    def encode_chunk(self, wave: torch.Tensor) -> torch.Tensor:
        b, c, s = wave.shape
        x = wave.reshape(b, c, s // PATCH, PATCH).permute(0, 1, 3, 2).reshape(b, c * PATCH, s // PATCH)
        return self.bottleneck.encode(self.encoder(x))

    def decode_chunk(self, z: torch.Tensor, noise: torch.Generator | None = None) -> torch.Tensor:
        x = self.decoder(self.bottleneck.decode(z, noise), noise)
        b = x.shape[0]
        return x.reshape(b, 2, PATCH, -1).permute(0, 1, 3, 2).reshape(b, 2, -1)

    @torch.no_grad()
    def encode(self, wave: torch.Tensor, chunk: int = 128, overlap: int = 32, check: Callable | None = None) -> torch.Tensor:
        """Waveform `[B, 2, S]` (44.1 kHz, S a multiple of 4096) -> latents; windows of `chunk` latents overlapping by
        `overlap` (the middle of the overlap is the seam) when longer."""
        total = wave.shape[-1] // RATIO
        wave = _pad_to(wave, self.align, -1)
        if total <= chunk:
            return self.encode_chunk(wave)[..., :total]
        hop = chunk - overlap
        starts = list(range(0, total - chunk + 1, hop))
        if starts[-1] != total - chunk:
            starts.append(total - chunk)
        out = wave.new_zeros(wave.shape[0], CHANNELS, total).float()
        half = overlap // 2
        for i, s in enumerate(starts):
            z = self.encode_chunk(wave[..., s * RATIO:(s + chunk) * RATIO])[..., :chunk].float()
            first, last = i == 0, i == len(starts) - 1
            lo, hi = (0 if first else half), (chunk if last else chunk - half)
            out[..., s + lo:s + hi] = z[..., lo:hi]
            if check is not None:
                check()
        return out

    @torch.no_grad()
    def decode(self, z: torch.Tensor, chunk: int = 128, overlap: int = 32, seed: int = 0, check: Callable | None = None) -> torch.Tensor:
        """Latents `[B, 256, L]` -> waveform `[B, 2, L * 4096]`, windowed like `encode` (the mask noise of the decoder
        is drawn from a generator seeded with `seed`)."""
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        total = z.shape[-1]
        if total <= chunk:
            return self.decode_chunk(z, gen)[..., : total * RATIO]
        hop = chunk - overlap
        starts = list(range(0, total - chunk + 1, hop))
        if starts[-1] != total - chunk:
            starts.append(total - chunk)
        out = z.new_zeros(z.shape[0], 2, total * RATIO).float()
        half = overlap // 2
        for i, s in enumerate(starts):
            w = self.decode_chunk(z[..., s:s + chunk], gen)[..., : chunk * RATIO].float()
            first, last = i == 0, i == len(starts) - 1
            lo, hi = (0 if first else half), (chunk if last else chunk - half)
            out[..., (s + lo) * RATIO:(s + hi) * RATIO] = w[..., lo * RATIO:hi * RATIO]
            if check is not None:
                check()
        return out


# ---- config from the file ----

_PARAM = (".parametrizations.weight.original0", ".weight_g"), (".parametrizations.weight.original1", ".weight_v")


def canon(items: dict[str, Any]) -> dict[str, Any]:
    """torch's weight-norm parametrisation names (`X.parametrizations.weight.original0/1`) -> the older `X.weight_g/_v`."""
    out = {}
    for k, v in items.items():
        for old, new in _PARAM:
            if k.endswith(old):
                k = k[: -len(old)] + new
        out[k] = v
    return out


def config_from_shapes(shapes: dict[str, tuple[int, ...]], prefix: str = "") -> dict[str, Any]:
    """SAME config from tensor shapes (`prefix`: `pretransform.model.` inside a Stable Audio 3 file, `` standalone)."""
    shapes = canon(shapes)
    def g(k: str) -> tuple[int, ...]:
        return shapes[prefix + k]

    width = g("encoder.layers.2.weight")[1]  # Linear(ch -> latent)
    latent = g("encoder.layers.2.weight")[0]
    def count(side: int, kind: str) -> int:
        pat = re.compile(re.escape(prefix) + kind + r"\.layers\." + str(side) + r"\.transformers\.(\d+)\.")
        return len({int(m.group(1)) for k in shapes if (m := pat.match(k))})

    depth = count(0, "encoder")
    dim_heads = g("encoder.layers.0.transformers.0.self_attn.q_norm.gamma")[0]
    qkv = g("encoder.layers.0.transformers.0.self_attn.to_qkv.weight")[0]
    differential = qkv == 5 * width
    ff_in = g("encoder.layers.0.transformers.0.ff.ff.0.proj.weight")[0]
    ff_mult = ff_in / 2 / width
    large = width >= 1536  # SAME-L: sliding window attention, no chunking; SAME-S: chunked with a shifted second half
    sine = 0
    dec_depth = count(3, "decoder")
    cfg = dict(channels=width, c_mults=[1], strides=[16], io_channels=2 * PATCH, latent_dim=latent, depth=depth, dec_depth=dec_depth,
               dim_heads=dim_heads, chunk_size=32, window=[1, 1] if large else None, midpoint_shift=not large, ff_mult=ff_mult,
               differential=differential, dyt=prefix + "encoder.layers.0.transformers.0.pre_norm.alpha" in shapes,
               conv_mapping=g("decoder.layers.3.mapping.weight_v")[2] == 3, sine_blocks=8 if large else sine,
               enc_mask_noise=0.001 if large else 0.0, dec_mask_noise=0.1 if large else 0.01)
    return cfg


# ---- weights ----

def fold_weight_norm(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """`X.weight_g` / `X.weight_v` -> `X.weight` (g * v / |v| over every dim but the first)."""
    state = canon(state)
    out = dict(state)
    for k in [k for k in state if k.endswith(".weight_v")]:
        base = k[: -len("_v")]
        v, gain = state[k].float(), state[base + "_g"].float()
        norm = v.flatten(1).norm(dim=1).view(-1, *([1] * (v.ndim - 1)))
        out[base] = gain * v / norm
        del out[k], out[base + "_g"]
    return out


def build(cfg: dict[str, Any], state: dict[str, torch.Tensor], dtype: torch.dtype) -> Same:
    """A SAME from a state dict (the `encoder.`, `decoder.`, `bottleneck.` tensors, names as the file's)."""
    with torch.device("meta"):
        net = Same(cfg)
    state = {k: v for k, v in fold_weight_norm(state).items() if not k.endswith("inv_freq")}
    missing, unexpected = net.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise ValueError(f"not a SAME layout ({len(missing)} missing, {len(unexpected)} unexpected tensors, e.g. {(missing or unexpected)[:3]})")
    return net.to(dtype).eval().requires_grad_(False)
