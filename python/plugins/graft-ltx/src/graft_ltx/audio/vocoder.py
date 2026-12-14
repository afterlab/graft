"""BigVGAN-style vocoder (anti-aliased snake activations) and its bandwidth-extension twin, original key layout.

The vocoder turns the VAE's log-mel (16 kHz, hop 160, stereo) into a 16 kHz waveform; the bandwidth extension computes a
causal log-mel of that waveform (n_fft 512, hop 80) and predicts a residual at 48 kHz, added to a x3 resampled copy.

Ported from diffusers (Apache-2.0) `pipelines/ltx2/vocoder.py`; see SOURCE.md.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def kaiser_sinc_filter1d(cutoff: float, half_width: float, kernel_size: int) -> torch.Tensor:
    if torch.get_default_device().type == "meta":  # a skeleton: the file supplies the filter
        return torch.zeros(kernel_size)
    delta_f = 4 * half_width
    half = kernel_size // 2
    amp = 2.285 * (half - 1) * math.pi * delta_f + 7.95
    if amp > 50.0:
        beta = 0.1102 * (amp - 8.7)
    elif amp >= 21.0:
        beta = 0.5842 * (amp - 21) ** 0.4 + 0.07886 * (amp - 21.0)
    else:
        beta = 0.0
    window = torch.kaiser_window(kernel_size, beta=beta, periodic=False)
    time = torch.arange(-half, half) + 0.5 if kernel_size % 2 == 0 else torch.arange(kernel_size) - half
    if cutoff == 0.0:
        return torch.zeros_like(time)
    time = 2 * cutoff * time
    sinc = torch.where(time == 0, torch.ones_like(time), torch.sin(math.pi * time) / math.pi / time)
    out = 2 * cutoff * window * sinc
    return out / out.sum()


class LowPass(nn.Module):
    def __init__(self, ratio: int, kernel: int):
        super().__init__()
        self.ratio, self.kernel = ratio, kernel
        self.pad_left, self.pad_right = kernel // 2 + (kernel % 2) - 1, kernel // 2
        self.register_buffer("filter", kaiser_sinc_filter1d(0.5 / ratio, 0.6 / ratio, kernel).view(1, 1, kernel))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.pad_left, self.pad_right), mode="replicate")
        return F.conv1d(x, self.filter.to(x.dtype).expand(x.shape[1], -1, -1), stride=self.ratio, groups=x.shape[1])


class Down1d(nn.Module):
    def __init__(self, ratio: int, kernel: int):
        super().__init__()
        self.lowpass = LowPass(ratio, kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lowpass(x)


class Up1d(nn.Module):
    def __init__(self, ratio: int = 2, kernel: int | None = None, window: str = "kaiser", persistent: bool = True):
        super().__init__()
        self.ratio = ratio
        if window == "hann":
            rolloff, width_f = 0.99, 6
            width = math.ceil(width_f / rolloff)
            self.kernel = 2 * width * ratio + 1
            self.pad, self.pad_left, self.pad_right = width, 2 * width * ratio, self.kernel - ratio
            axis = (torch.arange(self.kernel) / ratio - width) * rolloff
            win = torch.cos(axis.clamp(-width_f, width_f) * math.pi / width_f / 2) ** 2
            filt = (torch.sinc(axis) * win * rolloff / ratio).view(1, 1, -1)
        else:
            self.kernel = int(6 * ratio // 2) * 2 if kernel is None else kernel
            self.pad = self.kernel // ratio - 1
            self.pad_left = self.pad * ratio + (self.kernel - ratio) // 2
            self.pad_right = self.pad * ratio + (self.kernel - ratio + 1) // 2
            filt = kaiser_sinc_filter1d(0.5 / ratio, 0.6 / ratio, self.kernel).view(1, 1, self.kernel)
        self.register_buffer("filter", filt, persistent=persistent)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.pad, self.pad), mode="replicate")
        x = self.ratio * F.conv_transpose1d(x, self.filter.to(x.dtype).expand(x.shape[1], -1, -1), stride=self.ratio, groups=x.shape[1])
        return x[..., self.pad_left: -self.pad_right]


class SnakeBeta(nn.Module):
    """`x + sin^2(alpha x) / beta` with log-scale parameters."""

    def __init__(self, channels: int, eps: float = 1e-9):
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha, beta = self.alpha.exp().view(1, -1, 1), self.beta.exp().view(1, -1, 1)
        return x + (1.0 / (beta + self.eps)) * torch.sin(x * alpha).pow(2)


class AntiAliasAct(nn.Module):
    def __init__(self, channels: int, ratio: int = 2, kernel: int = 12):
        super().__init__()
        self.upsample = Up1d(ratio, kernel)
        self.act = SnakeBeta(channels)
        self.downsample = Down1d(ratio, kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.downsample(self.act(self.upsample(x)))


class ResBlock(nn.Module):
    def __init__(self, channels: int, kernel: int, dilations: list[int]):
        super().__init__()
        n = len(dilations)
        self.convs1 = nn.ModuleList([nn.Conv1d(channels, channels, kernel, dilation=d, padding="same") for d in dilations])
        self.convs2 = nn.ModuleList([nn.Conv1d(channels, channels, kernel, padding="same") for _ in range(n)])
        self.acts1 = nn.ModuleList([AntiAliasAct(channels) for _ in range(n)])
        self.acts2 = nn.ModuleList([AntiAliasAct(channels) for _ in range(n)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for a1, c1, a2, c2 in zip(self.acts1, self.convs1, self.acts2, self.convs2):
            x = x + c2(a2(c1(a1(x))))
        return x


class Vocoder(nn.Module):
    """Mel `[B, 2, T, 64]` -> waveform `[B, 2, T * prod(rates)]` (no bias or tanh at the end)."""

    def __init__(self, cin: int, hidden: int, cout: int, rates: list[int], kernels: list[int], res_kernels: list[int],
                 res_dilations: list[list[int]]):
        super().__init__()
        self.conv_pre = nn.Conv1d(cin, hidden, 7, padding=3)
        self.ups, self.resblocks = nn.ModuleList(), nn.ModuleList()
        c = hidden
        for rate, kern in zip(rates, kernels):
            self.ups.append(nn.ConvTranspose1d(c, c // 2, kern, stride=rate, padding=(kern - rate) // 2))
            c //= 2
            for rk, rd in zip(res_kernels, res_dilations):
                self.resblocks.append(ResBlock(c, rk, rd))
        self.act_post = AntiAliasAct(c)
        self.conv_post = nn.Conv1d(c, cout, 7, padding=3, bias=False)
        self.per = len(res_kernels)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = self.conv_pre(mel.transpose(2, 3).flatten(1, 2))
        for i, up in enumerate(self.ups):
            x = up(x)
            x = torch.stack([self.resblocks[j](x) for j in range(i * self.per, (i + 1) * self.per)]).mean(0)
        return self.conv_post(self.act_post(x))


class CausalSTFT(nn.Module):
    def __init__(self, n_fft: int, hop: int):
        super().__init__()
        self.hop, self.win = hop, n_fft
        self.register_buffer("forward_basis", torch.zeros(n_fft + 2, 1, n_fft))
        self.register_buffer("inverse_basis", torch.zeros(n_fft + 2, 1, n_fft))

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        """Magnitude `[N, n_fft / 2 + 1, frames]` of the causal (left-padded) STFT of `[N, S]`."""
        x = F.pad(wave.unsqueeze(1), (max(0, self.win - self.hop), 0))
        spec = F.conv1d(x, self.forward_basis, stride=self.hop)
        n = spec.shape[1] // 2
        return torch.sqrt(spec[:, :n] ** 2 + spec[:, n:] ** 2)


class MelSTFT(nn.Module):
    def __init__(self, n_fft: int, hop: int, mels: int):
        super().__init__()
        self.stft_fn = CausalSTFT(n_fft, hop)
        self.register_buffer("mel_basis", torch.zeros(mels, n_fft // 2 + 1))

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        return torch.log(torch.clamp(torch.matmul(self.mel_basis.to(wave.dtype), self.stft_fn(wave)), min=1e-5))


class VocoderWithBWE(nn.Module):
    """16 kHz vocoder, then bandwidth extension to 48 kHz."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        v, b = cfg["vocoder"], cfg["bwe"]
        self.vocoder = Vocoder(128, int(v["upsample_initial_channel"]), 2, v["upsample_rates"], v["upsample_kernel_sizes"],
                               v["resblock_kernel_sizes"], v["resblock_dilation_sizes"])
        self.bwe_generator = Vocoder(128, int(b["upsample_initial_channel"]), 2, b["upsample_rates"], b["upsample_kernel_sizes"],
                                     b["resblock_kernel_sizes"], b["resblock_dilation_sizes"])
        self.mel_stft = MelSTFT(int(b["n_fft"]), int(b["hop_length"]), int(b["num_mels"]))
        self.hop = int(b["hop_length"])
        self.in_rate, self.out_rate = int(b["input_sampling_rate"]), int(b["output_sampling_rate"])


def vocoder_config(meta_config: dict[str, Any]) -> dict[str, Any]:
    """The file's `vocoder` block (`vocoder` and `bwe` sections), else the LTX-2.5 values."""
    found = meta_config.get("vocoder") or {}
    voc = {"upsample_initial_channel": 1536, "upsample_rates": [5, 2, 2, 2, 2, 2], "upsample_kernel_sizes": [11, 4, 4, 4, 4, 4],
           "resblock_kernel_sizes": [3, 7, 11], "resblock_dilation_sizes": [[1, 3, 5]] * 3}
    bwe = {"upsample_initial_channel": 512, "upsample_rates": [6, 5, 2, 2, 2], "upsample_kernel_sizes": [12, 11, 4, 4, 4],
           "resblock_kernel_sizes": [3, 7, 11], "resblock_dilation_sizes": [[1, 3, 5]] * 3, "n_fft": 512, "hop_length": 80,
           "num_mels": 64, "input_sampling_rate": 16000, "output_sampling_rate": 48000}
    voc.update({k: v for k, v in (found.get("vocoder") or {}).items() if k in voc})
    bwe.update({k: v for k, v in (found.get("bwe") or {}).items() if k in bwe})
    return {"vocoder": voc, "bwe": bwe}


def run(module: VocoderWithBWE, resampler: nn.Module, mel: torch.Tensor) -> torch.Tensor:
    """Log-mel `[B, 2, T, 64]` -> waveform `[B, 2, T * 160 * 3]` at 48 kHz in -1..1."""
    x = module.vocoder(mel)
    b, c, n = x.shape
    if n % module.hop:
        x = F.pad(x, (0, module.hop - n % module.hop))
    m = module.mel_stft(x.flatten(0, 1)).unflatten(0, (-1, c))  # [B, C, mels, frames]
    residual = module.bwe_generator(m.transpose(2, 3))
    out = torch.clamp(residual + resampler(x), -1, 1)
    return out[..., : n * module.out_rate // module.in_rate]
