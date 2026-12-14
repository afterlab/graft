"""The ACE Music V1 Flash audio decoder: a convolutional spectral decoder (128-channel latents at 25 frames per
second -> left and right complex spectra) and a centred inverse STFT (fft 4096, hop 480) to 48 kHz stereo, decoded in
overlapping chunks of 128 frames.

Network from EAR_VAE2 (Eps-Acoustic-Revolution-Lab, Apache-2.0) as ACE-Music/ACE-Music-V1-Flash ships it
(`acemusic/backend/pytorch/audio_decoder_model.py`, `audio_decoder.py`, Apache-2.0). The release stores the
convolutions channel-last with weight norm folded in and the SnakeBeta factors folded (alpha = exp(alpha),
inverse_beta = 1 / (exp(beta) + eps)), so the modules here are plain convolutions and a folded Snake.
"""

from __future__ import annotations

from typing import Any, Iterator

import torch
from torch import nn
from torch.nn import functional as F

FFT = 4096
HOP = 480
SAMPLES_PER_LATENT = 1920
CHUNK = 128
CHUNK_OVERLAP = 32
LATENT = 128
WIDTH = 128
STAGES = [(8, 8, (2, 2)), (8, 4, (2, 2)), (4, 4, (1, 2)), (4, 4, (1, 2)), (4, 2, (1, 4)), (2, 2, (1, 2)), (2, 1, (1, 2))]


class Snake(nn.Module):
    """SnakeBeta with folded factors: x + sin(alpha x)^2 * inverse_beta (per channel [B, C, T] or per bin [B, C, T, F])."""

    def __init__(self, n: int, spectral: bool):
        super().__init__()
        self.register_buffer("alpha", torch.ones(n))
        self.register_buffer("inverse_beta", torch.ones(n))
        self.shape = (1, 1, 1, -1) if spectral else (1, -1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.sin(x * self.alpha.view(self.shape))
        return x + y * y * self.inverse_beta.view(self.shape)


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, stride: tuple[int, int], bins: int):
        super().__init__()
        self.act = Snake(bins, True)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)

        def kp(s: int) -> tuple[int, int]:
            k = max(3, 2 * s)
            return k, (k - s) // 2

        (kt, pt), (kf, pf) = kp(stride[0]), kp(stride[1])
        self.transposed_conv = nn.ConvTranspose2d(cout, cout, (kt, kf), padding=(pt, pf), stride=stride)
        self.stride = stride
        self.has_shortcut = cin != cout or stride != (1, 1)
        if self.has_shortcut:
            self.projection = nn.Conv2d(cin, cout, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        short = self.projection(x) if self.has_shortcut else x
        if self.stride != (1, 1):
            short = F.interpolate(short, scale_factor=self.stride, mode="nearest")
        x = self.conv1(self.act(x))
        x = self.transposed_conv(self.act(x))
        if x.shape[2:] != short.shape[2:]:
            t0, f0 = (x.shape[2] - short.shape[2]) // 2, (x.shape[3] - short.shape[3]) // 2
            x = x[:, :, t0: t0 + short.shape[2], f0: f0 + short.shape[3]]
        return x + short


class Bottleneck(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        mid = max(cin, cout)
        self.act = Snake(cin, False)
        self.conv1 = nn.Conv1d(cin, mid, 1)
        self.act2 = Snake(mid, False)
        self.conv2 = nn.Conv1d(mid, cout, 1)
        self.shortcut = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.act2(self.conv1(self.act(x)))) + self.shortcut(x)


class SpecDecoder(nn.Module):
    def __init__(self, c0: int = WIDTH, d: int = LATENT, n_fft: int = FFT):
        super().__init__()
        self.c0 = c0
        bins = n_fft // 2
        self.bottleneck_block = Bottleneck(d, 64 * c0)
        self.pre_split_block = Block(8 * c0, 16 * c0, (1, 1), bins // 256)
        divisors = (256, 128, 64, 32, 16, 4, 2)
        self.decoder_stream = nn.ModuleList(Block(i * c0, o * c0, s, bins // fd) for (i, o, s), fd in zip(STAGES, divisors))
        self.output_conv = nn.Conv2d(c0, 2, 7, padding=3)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.bottleneck_block(z)
        b, _, t = z.shape
        z = z.reshape(b, 8 * self.c0, 8, t).permute(0, 1, 3, 2)
        z = self.pre_split_block(z)
        left, right = torch.chunk(z, 2, dim=1)
        return self._branch(left), self._branch(right)

    def _branch(self, z: torch.Tensor) -> torch.Tensor:
        for block in self.decoder_stream:
            z = block(z)
        return self.output_conv(z)


def convert_state(state: dict[str, torch.Tensor], model: SpecDecoder) -> dict[str, torch.Tensor]:
    """The release's channel-last weights in torch layouts ([out, kh, kw, in] -> [out, in, kh, kw]; transposed convs
    [out, kh, kw, in] -> [in, out, kh, kw]; 1x1 convs [out, in] -> [out, in, 1(, 1)])."""
    out = dict(state)
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
            key = name + ".weight"
            v = out[key]
            if v.ndim == 2:
                v = v.reshape(module.weight.shape)
            elif isinstance(module, nn.ConvTranspose2d):
                v = v.permute(3, 0, 1, 2)
            else:
                v = v.permute(0, 3, 1, 2)
            out[key] = v.contiguous()
    return out


def stored_shapes(model: SpecDecoder) -> dict[str, tuple[int, ...]]:
    """Tensor shapes in the release's stored layout (for dry loads of headers)."""
    shapes = {}
    for name, t in model.state_dict().items():
        shapes[name] = tuple(t.shape)
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
            s = tuple(module.weight.shape)
            if isinstance(module, nn.Conv1d):
                shapes[name + ".weight"] = s[:2]
            elif isinstance(module, nn.ConvTranspose2d):
                shapes[name + ".weight"] = (s[1], s[2], s[3], s[0])
            elif s[2:] == (1, 1):
                shapes[name + ".weight"] = s[:2]
            else:
                shapes[name + ".weight"] = (s[0], s[2], s[3], s[1])
    return shapes


def istft_center(spec: torch.Tensor, window: torch.Tensor, length: int) -> torch.Tensor:
    """Centred inverse STFT starting exactly at sample 0 ([B, bins, T] complex -> [B, length])."""
    wav = torch.istft(spec, n_fft=FFT, hop_length=HOP, win_length=FFT, window=window, center=True, length=length + HOP // 2,
                      onesided=True)
    return wav[:, :length]


class AudioDecoder(nn.Module):
    def __init__(self, net: SpecDecoder, half: bool = False):
        super().__init__()
        self.net = net
        self.half_compute = half
        self.register_buffer("window", torch.hann_window(FFT), persistent=False)

    @property
    def device(self) -> torch.device:
        return self.net.output_conv.weight.device

    def decode_chunk(self, latent: torch.Tensor) -> torch.Tensor:
        """[frames, 128] -> [frames * 1920, 2]."""
        feats = latent.T.unsqueeze(0).to(self.device, self.net.output_conv.weight.dtype)
        left, right = self.net(feats)
        stereo = torch.cat((left, right), dim=0).float()
        spec = torch.complex(stereo[:, 0], stereo[:, 1]).transpose(1, 2)
        spec = F.pad(spec, (0, 0, 0, 1))  # the head omits the Nyquist bin
        window = self.window.to(spec.device)
        return istft_center(spec, window, len(latent) * SAMPLES_PER_LATENT).transpose(0, 1).contiguous()

    def iter_pcm(self, latent: torch.Tensor, *, start_sample: int = 0, check: Any = None) -> Iterator[torch.Tensor]:
        """Stable consecutive [samples, 2] pieces from a window-local sample offset; chunks of 128 frames overlap by 32
        and each owns its samples up to half the overlap (the last chunk is aligned to the end)."""
        total = len(latent)
        spl = SAMPLES_PER_LATENT
        if not 0 <= start_sample <= total * spl:
            raise ValueError("start_sample outside the latent window")
        if start_sample == total * spl:
            return
        last = max(0, total - CHUNK)
        starts = list(range(0, last, CHUNK - CHUNK_OVERLAP)) + [last]
        position = start_sample
        for start in starts:
            end = min(total, start + CHUNK)
            stable_end = end if start == last else end - CHUNK_OVERLAP // 2
            if stable_end * spl <= position:
                continue
            if check is not None:
                check()
            audio = self.decode_chunk(latent[start:end])
            yield audio[position - start * spl: (stable_end - start) * spl]
            position = stable_end * spl

    def decode(self, latent: torch.Tensor, *, start_sample: int = 0, check: Any = None) -> torch.Tensor:
        pieces = [p.float().cpu() for p in self.iter_pcm(latent, start_sample=start_sample, check=check)]
        return torch.cat(pieces) if pieces else torch.empty((0, 2))
