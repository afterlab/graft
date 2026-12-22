"""The DAC decoder of MOSS-SoundEffect v2.0: the 128-dimension continuous variant of the Descript audio codec (48 kHz, mono) that
turns the DiT's latents into a waveform. Only the decoding half is built: `post_quant_conv` and `decoder.model.*`
(snake activations, weight-normalised transposed convolutions and dilated residual units); the encoder and the quantiser of the
file are not read.

Re-expressed from OpenMOSS/MOSS-TTS `moss_soundeffect_v2` `dac_vae.py` (Apache-2.0, SOURCE.md). The release is a pickle
(`{"state_dict", "metadata": {"kwargs"}}`): it is read weights-only. Weight normalisation (`weight_g` / `weight_v`, or the
`parametrizations` names of a newer torch) is folded into one weight at load.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

SNAKE_EPS = 1e-9


class Snake1d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.alpha.to(x.dtype)
        return x + (a + SNAKE_EPS).reciprocal() * torch.sin(a * x).pow(2)


class ResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int) -> None:
        super().__init__()
        self.block = nn.Sequential(Snake1d(dim), nn.Conv1d(dim, dim, 7, dilation=dilation, padding=(6 * dilation) // 2), Snake1d(dim),
                                   nn.Conv1d(dim, dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        return (x[..., pad:-pad] if pad > 0 else x) + y


class DecoderBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            Snake1d(cin),
            nn.ConvTranspose1d(cin, cout, 2 * stride, stride, padding=math.ceil(stride / 2), output_padding=stride % 2),
            ResidualUnit(cout, 1), ResidualUnit(cout, 3), ResidualUnit(cout, 9))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Decoder(nn.Module):
    def __init__(self, latent: int, channels: int, rates: list[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Conv1d(latent, channels, 7, padding=3)]
        for i, stride in enumerate(rates):
            layers.append(DecoderBlock(channels // 2**i, channels // 2 ** (i + 1), stride))
        out = channels // 2 ** len(rates)
        layers += [Snake1d(out), nn.Conv1d(out, 1, 7, padding=3), nn.Tanh()]
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class DacDecoder(nn.Module):
    """`decode(z [B, latent, T]) -> [B, 1, T * hop]`."""

    def __init__(self, latent: int, channels: int, rates: list[int], sample_rate: int) -> None:
        super().__init__()
        self.latent, self.rates, self.sample_rate = latent, list(rates), int(sample_rate)
        self.hop = math.prod(rates)
        self.post_quant_conv = nn.Conv1d(latent, latent, 1)
        self.decoder = Decoder(latent, channels, rates)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.post_quant_conv(z))


def fold_weight_norm(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """`weight` = v * g / |v| over every dimension but the first, for each `weight_g` / `weight_v` pair (or each
    `parametrizations.weight.original0` / `original1` pair); other tensors pass."""
    out: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if k.endswith(".weight_g") or k.endswith(".parametrizations.weight.original0"):
            continue
        if k.endswith(".weight_v"):
            base, g = k[: -len(".weight_v")], state[k[: -len("_v")] + "_g"]
        elif k.endswith(".parametrizations.weight.original1"):
            base, g = k[: -len(".parametrizations.weight.original1")], state[k[:-1] + "0"]
        else:
            out[k] = v
            continue
        v, g = v.float(), g.float()
        norm = v.reshape(v.shape[0], -1).norm(dim=1).reshape(-1, *([1] * (v.dim() - 1)))
        out[base + ".weight"] = v * (g / norm)
    return out


def config_from_state(state: dict[str, torch.Tensor], meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """latent width, channels, the up-sampling rates and the sample rate of a state dict (folded or not): the shapes give the
    network (a transposed convolution has kernel 2 * stride), the file's own metadata the sample rate."""
    first = state.get("decoder.model.0.weight", state.get("decoder.model.0.weight_v"))
    if first is None or "post_quant_conv.weight" not in state and "post_quant_conv.weight_v" not in state:
        raise KeyError("decoder.model.0 / post_quant_conv")
    rates, i = [], 1
    while True:
        w = state.get(f"decoder.model.{i}.block.1.weight", state.get(f"decoder.model.{i}.block.1.weight_v"))
        if w is None:
            break
        rates.append(int(w.shape[2]) // 2)
        i += 1
    if not rates:
        raise KeyError("decoder.model.1.block.1")
    rate = int((meta or {}).get("sample_rate") or 0)
    if rate <= 0:
        raise ValueError("the file does not say its sample rate")
    return {"latent": int(first.shape[1]), "channels": int(first.shape[0]), "rates": rates, "sample_rate": rate}


def build(state: dict[str, torch.Tensor], meta: dict[str, Any] | None, dtype: torch.dtype) -> DacDecoder:
    """The decoder of a state dict read from the release's file (encoder and quantiser tensors are left out)."""
    keep = {k: v for k, v in state.items() if k.startswith(("decoder.", "post_quant_conv."))}
    c = config_from_state(keep, meta)
    keep = fold_weight_norm(keep)
    with torch.device("meta"):
        net = DacDecoder(c["latent"], c["channels"], c["rates"], c["sample_rate"])
    keep = {k: v.to(dtype) for k, v in keep.items()}
    missing, unexpected = net.load_state_dict(keep, strict=False, assign=True)
    if missing or unexpected:
        raise ValueError(f"not the MOSS-SoundEffect DAC decoder ({len(missing)} missing, {len(unexpected)} unexpected tensors, "
                         f"e.g. {(missing or unexpected)[:3]})")
    return net.eval().requires_grad_(False)
