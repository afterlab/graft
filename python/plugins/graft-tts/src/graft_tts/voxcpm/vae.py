"""AudioVAE V2 of VoxCPM2 on plain torch: a causal convolutional encoder (16 kHz in, 25 latent frames a second) and a causal decoder with
sample-rate conditioning (48 kHz out). The weight-normalised convolutions of the checkpoint are folded into plain weights when it loads.
The decoder streams: each causal convolution keeps the end of what it saw, so decoding patch after patch gives the samples one call over
all of them gives. Follows OpenBMB/VoxCPM (Apache-2.0) modules/audiovae/audio_vae_v2.py."""

from __future__ import annotations

import bisect
import contextlib
import math
from collections.abc import Iterator

import torch
import torch.nn.functional as F
from torch import nn

from .config import VAEConfig


class Snake(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)


class CausalConv(nn.Conv1d):
    """A 1-D convolution padded on the left only (`left` samples). While streaming it keeps the last `left` input samples."""

    def __init__(self, cin: int, cout: int, kernel: int, *, stride: int = 1, dilation: int = 1, groups: int = 1, left: int = 0,
                 bias: bool = True):
        super().__init__(cin, cout, kernel, stride=stride, dilation=dilation, groups=groups, bias=bias)
        self.left = left
        self.state: torch.Tensor | None = None
        self.streaming = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.left:
            return super().forward(x)
        if not self.streaming:
            return super().forward(F.pad(x, (self.left, 0)))
        prev = self.state if self.state is not None else x.new_zeros(x.shape[0], x.shape[1], self.left)
        x = torch.cat([prev, x], dim=-1)
        self.state = x[..., -self.left :]
        return super().forward(x)


class CausalConvTranspose(nn.ConvTranspose1d):
    """A transposed convolution whose last `trim` samples are cut. While streaming it keeps the last input frames the next output needs."""

    def __init__(self, cin: int, cout: int, kernel: int, *, stride: int, trim: int):
        super().__init__(cin, cout, kernel, stride=stride)
        self.trim = trim
        self.context = (kernel - 1) // stride
        self.state: torch.Tensor | None = None
        self.streaming = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.streaming or not self.context:
            y = super().forward(x)
            return y[..., : y.shape[-1] - self.trim] if self.trim else y
        prev = self.state if self.state is not None else x.new_zeros(x.shape[0], x.shape[1], self.context)
        x = torch.cat([prev, x], dim=-1)
        self.state = x[..., -self.context :]
        y = super().forward(x)
        return y[..., self.context * self.stride[0] : y.shape[-1] - self.trim]


def _pad(stride: int) -> int:
    """Upstream's padding=ceil(stride/2), output_padding=stride%2 of a stride convolution as samples: the left padding, or the cut."""
    return 2 * math.ceil(stride / 2) - stride % 2


class ResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int, groups: int):
        super().__init__()
        self.block = nn.Sequential(Snake(dim), CausalConv(dim, dim, 7, dilation=dilation, groups=groups, left=6 * dilation), Snake(dim),
                                   CausalConv(dim, dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class EncoderBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, groups: int):
        super().__init__()
        self.block = nn.Sequential(ResidualUnit(cin, 1, groups), ResidualUnit(cin, 3, groups), ResidualUnit(cin, 9, groups), Snake(cin),
                                   CausalConv(cin, cout, 2 * stride, stride=stride, left=_pad(stride)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, groups: int):
        super().__init__()
        self.input_channels = cin
        self.block = nn.Sequential(Snake(cin), CausalConvTranspose(cin, cout, 2 * stride, stride=stride, trim=_pad(stride)),
                                   ResidualUnit(cout, 1, groups), ResidualUnit(cout, 3, groups), ResidualUnit(cout, 9, groups))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, cfg: VAEConfig):
        super().__init__()
        d = cfg.encoder_dim
        layers: list[nn.Module] = [CausalConv(1, d, 7, left=6)]
        for stride in cfg.encoder_rates:
            d *= 2
            layers.append(EncoderBlock(d // 2, d, stride, d // 2 if cfg.depthwise else 1))
        self.block = nn.Sequential(*layers)
        self.fc_mu = CausalConv(d, cfg.latent_dim, 3, left=2)
        self.fc_logvar = CausalConv(d, cfg.latent_dim, 3, left=2)  # in the checkpoint; the mean is the latent

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_mu(self.block(x))


class ScaleBias(nn.Module):
    def __init__(self, dim: int, buckets: int):
        super().__init__()
        self.scale_embed = nn.Embedding(buckets, dim)
        self.bias_embed = nn.Embedding(buckets, dim)

    def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return x * self.scale_embed(idx)[..., None] + self.bias_embed(idx)[..., None]


class NoCondition(nn.Module):
    """The place of a layer without sample-rate conditioning in `sr_cond_model` (upstream leaves None there; no tensors either way)."""

    def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return x


class Decoder(nn.Module):
    def __init__(self, cfg: VAEConfig):
        super().__init__()
        latent, ch = cfg.latent_dim, cfg.decoder_dim
        if cfg.depthwise:
            layers: list[nn.Module] = [CausalConv(latent, latent, 7, groups=latent, left=6), CausalConv(latent, ch, 1)]
        else:
            layers = [CausalConv(latent, ch, 7, left=6)]
        out = ch
        for i, stride in enumerate(cfg.decoder_rates):
            cin, out = ch // 2**i, ch // 2 ** (i + 1)
            layers.append(DecoderBlock(cin, out, stride, out if cfg.depthwise else 1))
        layers += [Snake(out), CausalConv(out, 1, 7, left=6), nn.Tanh()]
        self.model = nn.ModuleList(layers)
        self.bounds = cfg.sr_bin_boundaries
        if self.bounds is not None:
            self.register_buffer("sr_bin_boundaries", torch.tensor(self.bounds, dtype=torch.int32))
            self.sr_cond_model = nn.ModuleList(ScaleBias(m.input_channels, len(self.bounds) + 1) if isinstance(m, DecoderBlock) else NoCondition()
                                               for m in layers)

    def forward(self, z: torch.Tensor, rate: int) -> torch.Tensor:
        if self.bounds is None:
            for layer in self.model:
                z = layer(z)
            return z
        idx = torch.full((z.shape[0],), bisect.bisect_left(self.bounds, rate), dtype=torch.long, device=z.device)  # torch.bucketize
        for layer, cond in zip(self.model, self.sr_cond_model):
            z = layer(cond(z, idx))
        return z


class AudioVAE(nn.Module):
    def __init__(self, cfg: VAEConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)

    def encode(self, wave: torch.Tensor) -> torch.Tensor:
        """A 16 kHz waveform [B, S] (S a multiple of the chunk) to latent frames [B, D, S / chunk]."""
        return self.encoder(wave[:, None])

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Latent frames [B, D, T] to a waveform [B, T * decode_chunk] at the output rate."""
        return self.decoder(z, self.cfg.out_sample_rate)[:, 0]

    @contextlib.contextmanager
    def streaming(self) -> Iterator["AudioVAE"]:
        """Inside, decode() continues from the previous call; leaving forgets it."""
        convs = [m for m in self.decoder.modules() if isinstance(m, (CausalConv, CausalConvTranspose))]
        for m in convs:
            m.streaming, m.state = True, None
        try:
            yield self
        finally:
            for m in convs:
                m.streaming, m.state = False, None


def fold_weight_norm(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """weight_g / weight_v pairs (torch.nn.utils.weight_norm) and parametrizations.weight.original0 / 1 to plain `weight` tensors."""
    out: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        for g_suffix, v_suffix in (("weight_g", "weight_v"), ("parametrizations.weight.original0", "parametrizations.weight.original1")):
            if key.endswith(g_suffix):
                stem = key[: -len(g_suffix)]  # "<module>." or "" at the top
                out[stem + "weight"] = torch._weight_norm(state[stem + v_suffix], value, 0)
                break
            if key.endswith(v_suffix):
                break
        else:
            out[key] = value
    return out
