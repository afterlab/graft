"""The MiniMax Music 3 Flow-VAE decoder ("dav", 123M): latents `[B, 128, L]` -> 44.1 kHz stereo, 512 samples per frame.

A DAC-style decoder (weight-normalised convolutions, Snake activations, transposed-convolution upsampling 8 8 4 2) run
on the two folded 64-channel streams (left, right) as a batch, ending in tanh. Decoding runs in exact tiles: each tile
is decoded with a halo of latent frames on both sides and cropped (the receptive field is far smaller than the halo),
so a five-minute song never needs the whole activation at once.

Canonical names are the single-file VAE's (`decoder.model.N`); the diffusers `vocoder` names are converted. Ported from
diffusers `MiniMaxMusic3Vocoder` (Apache-2.0; configs/minimax_music3/SOURCE.md).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import graft as g
import torch
from torch import nn

from graft_music.minimax_music3 import protocol as p
from graft_music.yue2.vae import WNConv

VAE_ID = "minimax_music3_dav"
LOADER = "graft_music.minimax_music3_dav"
TILE, HALO = 1024, 32


class Snake(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)


class Residual(nn.Module):
    def __init__(self, dim: int, dilation: int):
        super().__init__()
        self.block = nn.Sequential(Snake(dim), WNConv(dim, dim, 7, dilation=dilation, padding=3 * dilation), Snake(dim), WNConv(dim, dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class Up(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.block = nn.Sequential(Snake(cin), WNConv(cin, cout, 2 * stride, stride=stride, padding=math.ceil(stride / 2), transpose=True),
                                   Residual(cout, 1), Residual(cout, 3), Residual(cout, 9))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Decoder(nn.Module):
    def __init__(self, cin: int, hidden: int, strides: tuple[int, ...]):
        super().__init__()
        layers: list[nn.Module] = [WNConv(cin, hidden, 7, padding=3)]
        for i, s in enumerate(strides):
            layers.append(Up(hidden // 2 ** i, hidden // 2 ** (i + 1), s))
        out = hidden // 2 ** len(strides)
        layers += [Snake(out), WNConv(out, 1, 7, padding=3)]
        self.model = nn.Sequential(*layers)


class FlowVAEDecoder(nn.Module):
    def __init__(self, latent: int = 128, cin: int = 1024, hidden: int = 1536, strides: tuple[int, ...] = (8, 8, 4, 2)):
        super().__init__()
        self.latent_channels, self.strides = latent, tuple(strides)
        self.dec_in_proj = nn.Conv1d(latent // 2, cin, 1)
        self.decoder = Decoder(cin, hidden, self.strides)

    @property
    def hop(self) -> int:
        return math.prod(self.strides)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b, _, n = z.shape
        h = self.dec_in_proj(z.reshape(b * 2, self.latent_channels // 2, n))
        return torch.tanh(self.decoder.model(h)).reshape(b, 2, -1)


def _diffusers_name(key: str) -> str | None:
    """A diffusers vocoder name -> the single-file name."""
    parts = key.split(".")
    if parts[0] == "dec_in_proj":
        return key
    if parts[0] == "conv_in":
        return "decoder.model.0." + ".".join(parts[1:])
    if parts[0] == "blocks":
        i, rest = int(parts[1]) + 1, parts[2:]
        base = f"decoder.model.{i}.block."
        if rest[0] == "snake1":
            return base + "0." + ".".join(rest[1:])
        if rest[0] == "conv_t1":
            return base + "1." + ".".join(rest[1:])
        if rest[0].startswith("res_unit"):
            j = int(rest[0][len("res_unit"):]) + 1
            inner = {"snake1": "0", "conv1": "1", "snake2": "2", "conv2": "3"}[rest[1]]
            return base + f"{j}.block.{inner}." + ".".join(rest[2:])
    return None


def convert(state: dict[str, Any]) -> dict[str, Any]:
    if "decoder.model.0.weight_v" in state:
        return state
    if "conv_in.weight_v" not in state:
        raise ValueError("not a MiniMax Music 3 Flow-VAE decoder")
    blocks = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("blocks."))
    out = {}
    for key, value in state.items():
        if key.startswith("snake_out."):
            out[f"decoder.model.{blocks + 1}." + key.split(".", 1)[1]] = value
        elif key.startswith("conv_out."):
            out[f"decoder.model.{blocks + 2}." + key.split(".", 1)[1]] = value
        else:
            name = _diffusers_name(key)
            if name is None:
                raise ValueError(f"unexpected vocoder key {key}")
            out[name] = value
    return out


def config(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any] | None:
    """Sizes of a Flow-VAE decoder from canonical or diffusers shapes, or None."""
    try:
        shapes = {k: tuple(v.shape) for k, v in convert({k: torch.empty(v, device="meta") for k, v in shapes.items()}).items()}
    except (ValueError, KeyError):
        return None
    proj, first = shapes.get("dec_in_proj.weight"), shapes.get("decoder.model.0.weight_v")
    if proj is None or first is None or len(proj) != 3 or first[2] != 7:
        return None
    strides, i = [], 1
    while f"decoder.model.{i}.block.1.weight_v" in shapes:
        strides.append(shapes[f"decoder.model.{i}.block.1.weight_v"][2] // 2)
        i += 1
    if not strides or f"decoder.model.{i + 1}.weight_v" not in shapes or shapes[f"decoder.model.{i + 1}.weight_v"][0] != 1:
        return None
    return {"latent": 2 * proj[1], "cin": proj[0], "hidden": first[0], "strides": strides}


def detect(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any] | None:
    cfg = config(shapes)
    if cfg is None or math.prod(cfg["strides"]) != p.HOP:
        return None
    return {"arch": "minimax_music3", "latent_channels": cfg["latent"], "can_encode": False, "sample_rate": p.SAMPLE_RATE,
            "audio_channels": 2, "label": "MiniMax Music 3 Flow-VAE decoder (44.1 kHz stereo)"}


def _device(module: FlowVAEDecoder) -> torch.device:
    return module.dec_in_proj.weight.device


def encode(module: Any, waveform: torch.Tensor, **_: Any) -> torch.Tensor:
    raise g.UserError("the MiniMax Music 3 Flow-VAE file is a decoder only; it cannot encode audio")


def decode(module: FlowVAEDecoder, samples: torch.Tensor, *, check: Callable | None = None, tile: int | None = None, **_: Any) -> torch.Tensor:
    """Latents `[B, 128, L]` -> stereo waveform `[B, 2, 512 L]` in -1..1 at 44.1 kHz (float32, CPU)."""
    z = samples
    if z.ndim == 2:
        z = z.unsqueeze(0)
    if z.ndim != 3 or z.shape[1] != module.latent_channels:
        raise g.UserError(f"a MiniMax Music 3 latent is [B, {module.latent_channels}, frames], got {tuple(samples.shape)}")
    dev, dtype = _device(module), module.dec_in_proj.weight.dtype
    size, frames, hop = int(tile or TILE), z.shape[-1], module.hop
    out = []
    for item in z.split(1):
        parts = []
        for start in range(0, frames, size):
            end = min(frames, start + size)
            left, right = max(0, start - HALO), min(frames, end + HALO)
            wave = module(item[..., left:right].to(dev, dtype)).cpu()
            wave = wave.float() if wave.dtype != torch.float64 else wave
            crop = (start - left) * hop
            parts.append(wave[..., crop:crop + (end - start) * hop])
            if check is not None:
                check()
        out.append(torch.cat(parts, -1))
    return torch.cat(out)


@g.model_loader(LOADER)
def load(descriptor: dict[str, Any]) -> FlowVAEDecoder:
    from graft_core.family.descriptor import torch_dtype
    from graft_core.loading.state_dict import open_state_dict

    dtype = torch_dtype(descriptor.get("dtype", "fp32"))
    try:
        state = convert(open_state_dict(descriptor["path"], dtype=dtype))
    except ValueError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', 'VAE')}: {err}") from err
    cfg = config({k: tuple(v.shape) for k, v in state.items()})
    if cfg is None:
        raise g.ModelLoadError(f"{descriptor.get('name', 'VAE')}: not a MiniMax Music 3 Flow-VAE decoder")
    with torch.device("meta"):
        module = FlowVAEDecoder(cfg["latent"], cfg["cin"], cfg["hidden"], tuple(cfg["strides"]))
    want = module.state_dict()
    missing, unexpected = sorted(set(want) - set(state)), sorted(set(state) - set(want))
    if missing or unexpected:
        raise g.ModelLoadError(f"{descriptor.get('name', 'VAE')}: does not match the Flow-VAE layout "
                               f"(missing {missing[:3]}, unexpected {unexpected[:3]})")
    module.load_state_dict(state, assign=True)
    return module.eval().requires_grad_(False)
