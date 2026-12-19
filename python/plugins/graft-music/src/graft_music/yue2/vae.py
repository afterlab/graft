"""YuE2-Vae: the Oobleck audio autoencoder, 48 kHz stereo <-> 64-channel latents at 25 frames per second.

Strided convolutions with SnakeBeta activations and weight normalisation (strides 2 2 4 4 5 6 = 1920 samples per
frame, 64 base channels times 1 2 4 8 16 32). The encoder returns the posterior mean. Decoding runs in exact tiles: each
tile of `TILE` frames is decoded with `HALO` frames of context on both sides and cropped, which reproduces the
untiled waveform (the decoder's receptive field is smaller than the halo), so a long song never needs the whole
decoder activation at once. Always float32 (upstream validates the VAE in float32 only).

Oobleck and SnakeBeta come from stable-audio-tools (MIT, Copyright (c) 2023 Stability AI) and BigVGAN (MIT, Copyright
(c) 2022 NVIDIA CORPORATION), as carried by multimodal-art-projection/YuE `src/yue2/modeling_vae.py` (Apache-2.0);
configs/yue2/SOURCE.md has the notices.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import graft as g
import torch
import torch.nn.functional as F
from torch import nn

VAE_ID = "yue2_vae"
LOADER = "graft_music.yue2_vae"
SAMPLE_RATE = 48000
STRIDES = (2, 2, 4, 4, 5, 6)
MULTS = (1, 2, 4, 8, 16, 32)
HOP = math.prod(STRIDES)  # 1920
TILE, HALO = 1024, 16


class WNConv(nn.Module):
    """A convolution stored as weight normalisation (`weight_g`, `weight_v`; norm over all but the first dim)."""

    def __init__(self, cin: int, cout: int, kernel: int, *, stride: int = 1, padding: int = 0, dilation: int = 1,
                 bias: bool = True, transpose: bool = False):
        super().__init__()
        shape = (cin, cout, kernel) if transpose else (cout, cin, kernel)
        self.weight_g = nn.Parameter(torch.ones(shape[0], 1, 1))
        self.weight_v = nn.Parameter(torch.randn(shape))
        self.bias = nn.Parameter(torch.zeros(cout)) if bias else None
        self.stride, self.padding, self.dilation, self.transpose = stride, padding, dilation, transpose

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = self.weight_v
        w = self.weight_g * v / v.flatten(1).norm(dim=1).view(-1, 1, 1)
        if self.transpose:
            return F.conv_transpose1d(x, w, self.bias, stride=self.stride, padding=self.padding)
        return F.conv1d(x, w, self.bias, stride=self.stride, padding=self.padding, dilation=self.dilation)


class SnakeBeta(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha, beta = self.alpha.exp().view(1, -1, 1), self.beta.exp().view(1, -1, 1)
        return x + (1.0 / (beta + 1e-9)) * torch.sin(x * alpha).pow(2)


class Residual(nn.Module):
    def __init__(self, ch: int, dilation: int):
        super().__init__()
        self.layers = nn.Sequential(SnakeBeta(ch), WNConv(ch, ch, 7, dilation=dilation, padding=3 * dilation), SnakeBeta(ch),
                                    WNConv(ch, ch, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class Block(nn.Module):
    def __init__(self, *layers: nn.Module):
        super().__init__()
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def _encoder_block(cin: int, cout: int, stride: int) -> Block:
    return Block(Residual(cin, 1), Residual(cin, 3), Residual(cin, 9), SnakeBeta(cin),
                 WNConv(cin, cout, 2 * stride, stride=stride, padding=math.ceil(stride / 2)))


def _decoder_block(cin: int, cout: int, stride: int) -> Block:
    return Block(SnakeBeta(cin), WNConv(cin, cout, 2 * stride, stride=stride, padding=math.ceil(stride / 2), transpose=True),
                 Residual(cout, 1), Residual(cout, 3), Residual(cout, 9))


class Encoder(nn.Module):
    def __init__(self, ch: int, latent: int, audio: int = 2):
        super().__init__()
        m = (1,) + MULTS
        layers = [WNConv(audio, ch, 7, padding=3)]
        layers += [_encoder_block(m[i] * ch, m[i + 1] * ch, STRIDES[i]) for i in range(len(STRIDES))]
        layers += [SnakeBeta(m[-1] * ch), WNConv(m[-1] * ch, 2 * latent, 3, padding=1)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class Decoder(nn.Module):
    def __init__(self, ch: int, latent: int, audio: int = 2):
        super().__init__()
        m = (1,) + MULTS
        layers = [WNConv(latent, m[-1] * ch, 7, padding=3)]
        layers += [_decoder_block(m[i] * ch, m[i - 1] * ch, STRIDES[i - 1]) for i in range(len(STRIDES), 0, -1)]
        layers += [SnakeBeta(ch), WNConv(ch, audio, 7, padding=3, bias=False)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class YuE2VAE(nn.Module):
    def __init__(self, ch: int = 64, latent: int = 64, encoder: bool = True):
        super().__init__()
        self.latent_channels = latent
        if encoder:
            self.encoder = Encoder(ch, latent)
        self.decoder = Decoder(ch, latent)

    @property
    def can_encode(self) -> bool:
        return hasattr(self, "encoder")


def config(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any] | None:
    """Base channels, latent channels and whether an encoder is present, when the shapes are YuE2-Vae's; else None."""
    first = shapes.get("decoder.layers.0.weight_v")
    if first is None or len(first) != 3 or first[2] != 7:
        return None
    ch = first[0] // MULTS[-1]
    for i, stride in enumerate(reversed(STRIDES), start=1):  # decoder block i upsamples by the strides from the last
        up = shapes.get(f"decoder.layers.{i}.layers.1.weight_v")
        if up is None or up[2] != 2 * stride:
            return None
    if shapes.get("decoder.layers.8.weight_v") != (2, ch, 7):
        return None
    return {"channels": ch, "latent": first[1], "encoder": "encoder.layers.0.weight_v" in shapes}


def detect(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any] | None:
    cfg = config(shapes)
    if cfg is None:
        return None
    return {"arch": "yue2", "latent_channels": cfg["latent"], "can_encode": cfg["encoder"], "sample_rate": SAMPLE_RATE,
            "audio_channels": 2, "label": "YuE2 VAE (48 kHz stereo)"}


def _device(module: YuE2VAE) -> torch.device:
    return module.decoder.layers[0].weight_v.device


def encode(module: YuE2VAE, waveform: torch.Tensor, *, sample_rate: int | None = None, check: Callable | None = None,
           **_: Any) -> torch.Tensor:
    """Stereo waveform `[B, 2, S]` in -1..1 (mono is doubled; another rate is resampled) -> latents `[B, 64, S / 1920]`."""
    if not module.can_encode:
        raise g.UserError("this YuE2 VAE file has no encoder")
    wave = waveform.to(_device(module), torch.float32)
    wave = wave.unsqueeze(0) if wave.ndim == 2 else wave
    if wave.shape[1] == 1:
        wave = wave.expand(-1, 2, -1)
    if wave.shape[1] != 2:
        raise g.UserError(f"the YuE2 VAE takes mono or stereo audio, got {wave.shape[1]} channels")
    if sample_rate and int(sample_rate) != SAMPLE_RATE:
        from graft_core.toolkit.audio import resample_sinc as resample

        wave = resample(wave, int(sample_rate), SAMPLE_RATE)
    if wave.shape[-1] < HOP:
        raise g.UserError("the audio is shorter than one latent frame (40 ms)")
    out = []
    for item in wave.split(1):
        out.append(module.encoder(item).chunk(2, dim=1)[0])
        if check is not None:
            check()
    return torch.cat(out)


def decode(module: YuE2VAE, samples: torch.Tensor, *, check: Callable | None = None, tile: int | None = None, **_: Any) -> torch.Tensor:
    """Latents `[B, 64, L]` -> stereo waveform `[B, 2, 1920 L - 64]` at 48 kHz (float32, CPU, not clipped)."""
    z = samples.float()
    if z.ndim == 2:
        z = z.unsqueeze(0)
    if z.ndim != 3 or z.shape[1] != module.latent_channels:
        raise g.UserError(f"a YuE2 latent is [B, {module.latent_channels}, frames], got {tuple(samples.shape)}")
    dev, size = _device(module), int(tile or TILE)
    frames = z.shape[-1]
    out = []
    for item in z.split(1):
        parts = []
        for start in range(0, frames, size):
            end = min(frames, start + size)
            left, right = max(0, start - HALO), min(frames, end + HALO)
            wave = module.decoder(item[..., left:right].to(dev)).cpu()
            crop = (start - left) * HOP
            parts.append(wave[..., crop:crop + (end - start) * HOP])
            if check is not None:
                check()
        wave = torch.cat(parts, -1)
        out.append(wave[..., :HOP * frames - 64])  # the untiled decoder's length
    return torch.cat(out)


@g.model_loader(LOADER)
def load(descriptor: dict[str, Any]) -> YuE2VAE:
    from graft_core.toolkit.weights import open_state_dict

    state = open_state_dict(descriptor["path"], dtype=torch.float32)
    cfg = config({k: tuple(v.shape) for k, v in state.items()})
    if cfg is None:
        raise g.ModelLoadError(f"{descriptor.get('name', 'VAE')}: not a YuE2 VAE file")
    with torch.device("meta"):
        module = YuE2VAE(cfg["channels"], cfg["latent"], encoder=cfg["encoder"])
    want = module.state_dict()
    missing, unexpected = sorted(set(want) - set(state)), sorted(set(state) - set(want))
    if missing or unexpected:
        raise g.ModelLoadError(f"{descriptor.get('name', 'VAE')}: does not match the YuE2 VAE layout "
                               f"(missing {missing[:3]}, unexpected {unexpected[:3]})")
    module.load_state_dict(state, assign=True)
    return module.eval().requires_grad_(False)
