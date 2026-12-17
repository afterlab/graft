"""Perth implicit watermarker (resemble-ai/Perth, MIT, LICENSE-perth at the pack root): the small network that adds an inaudible
watermark to a magnitude spectrogram and the detector that reads it back. Re-written on torch's STFT (the upstream code needs
torchaudio, librosa and scipy); the layer names match upstream's checkpoint `perth_net_250000.pth.tar` (step 250000), the
model folder `perth-implicit` of this pack. The checkpoint is read with torch's restricted unpickler (weights_only), so no
pickled code runs; only the encoder and decoder tensors are kept."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .audio import resample

SAMPLE_RATE, N_FFT, HOP, WIN, HIDDEN, MAX_WMARK_FREQ = 32000, 2048, 320, 2048, 256, 2000
STFT_MAGNITUDE_MIN = 1e-9
SUBBAND = int(round((N_FFT // 2 + 1) * MAX_WMARK_FREQ / (SAMPLE_RATE / 2)))  # 128
CHECKPOINT = "perth_net_250000.pth.tar"


class Conv(nn.Module):
    def __init__(self, i, o, k, act=True):
        super().__init__()
        self.conv = nn.Conv1d(i, o, k, padding=(k - 1) // 2)
        self.act = nn.LeakyReLU() if act else None

    def forward(self, x):
        x = self.conv(x)
        return self.act(x) if self.act is not None else x


def _magmask(magspec, p=0.05):
    s = magspec.sum(dim=1)
    thresh = s.max(dim=1).values * p
    return (s > thresh[:, None]).float()


class Encoder(nn.Module):
    def __init__(self, hidden, subband):
        super().__init__()
        self.subband = subband
        self.layers = nn.Sequential(Conv(subband, hidden, 1), *[Conv(hidden, hidden, 7) for _ in range(5)], Conv(hidden, subband, 1, act=False))

    def forward(self, magspec):
        magspec = magspec.clone()
        mask = _magmask(magspec)[:, None]
        res = self.layers(magspec[:, : self.subband]) * mask
        magspec[:, : self.subband] += res
        return magspec, mask


def _branch(subband, hidden):
    return nn.Sequential(Conv(subband, hidden, 1), *[Conv(hidden, hidden, 7) for _ in range(5)], Conv(hidden, 2, 1, act=False))


def _masked_mean(x, m):
    return (x * m).sum(dim=2) / m.sum(dim=2)


class Decoder(nn.Module):
    def __init__(self, hidden, subband):
        super().__init__()
        self.subband = subband
        self.slow_layers, self.normal_layers, self.fast_layers = (_branch(subband, hidden) for _ in range(3))

    def forward(self, magspec):
        mask = _magmask(magspec.detach())[:, None]
        sub = magspec[:, : self.subband]
        t = sub.shape[2]
        wmarks, attns = [], []
        for layers, x in ((self.slow_layers, F.interpolate(sub, size=int(t * 1.25), mode="linear", align_corners=True)),
                          (self.normal_layers, sub),
                          (self.fast_layers, F.interpolate(sub, size=int(t * 0.75), mode="linear", align_corners=True))):
            out = layers(x)
            m = F.interpolate(mask, size=out.size(2), mode="nearest")
            attns.append(_masked_mean(out[:, :1], m))
            wmarks.append(_masked_mean(out[:, 1:], m))
        attn = F.softmax(torch.cat(attns, dim=1), dim=1)
        return (torch.cat(wmarks, dim=1) * attn).sum(dim=1)


class PerthNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder(HIDDEN, SUBBAND)
        self.decoder = Decoder(HIDDEN, SUBBAND)
        self.register_buffer("window", torch.hann_window(WIN), persistent=False)

    def signal_to_magphase(self, signal):
        spec = torch.stft(signal, N_FFT, hop_length=HOP, win_length=WIN, window=self.window, center=True, pad_mode="reflect", return_complex=True)
        mag = 20 * torch.log10(spec.abs().clamp(min=STFT_MAGNITUDE_MIN))
        min_db = 20 * np.log10(STFT_MAGNITUDE_MIN)
        return (mag - min_db) / (-min_db + 15), torch.angle(spec)

    def magphase_to_signal(self, mag, phase):
        min_db = 20 * np.log10(STFT_MAGNITUDE_MIN)
        mag = mag * (-min_db + 15) + min_db
        spec = 10.0 ** ((mag / 20).clip(max=10)) * torch.exp(1.0j * phase)
        return torch.istft(spec, N_FFT, hop_length=HOP, win_length=WIN, window=self.window, center=True)


class PerthWatermarker:
    """apply(wav, sr) returns the watermarked waveform; detect(wav, sr) returns the decoder's score (about 1 when watermarked,
    about 0 when not). Runs on the CPU: the network is small and works on a spectrogram."""

    def __init__(self, weights: Path):
        """`weights`: the model folder (holding `perth_net_250000.pth.tar`) or the checkpoint itself."""
        self.net = PerthNet()
        path = weights / CHECKPOINT if weights.is_dir() else weights
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        if not isinstance(state, dict):
            raise RuntimeError(f"{path.name} holds no Perth state dict")
        own = self.net.state_dict()
        # The training checkpoint also holds the upstream audio processor's buffers (ap.*), which this STFT does not use.
        state = {k: v for k, v in state.items() if k in own}
        missing, unexpected = self.net.load_state_dict(state, strict=False)
        if [k for k in missing if k != "window"] or unexpected:
            raise RuntimeError(f"Perth weights do not match: missing {missing}, unexpected {unexpected}")
        self.net.eval()

    @staticmethod
    def _to_32k(wav: np.ndarray, sample_rate: int) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
        return resample(x, sample_rate, SAMPLE_RATE)

    @torch.inference_mode()
    def apply(self, wav: np.ndarray, sample_rate: int) -> np.ndarray:
        signal = self._to_32k(wav, sample_rate)
        mag, phase = self.net.signal_to_magphase(signal)
        wm_mag, _ = self.net.encoder(mag[None])
        out = self.net.magphase_to_signal(wm_mag[0], phase)
        return resample(out, SAMPLE_RATE, sample_rate).numpy()

    @torch.inference_mode()
    def detect(self, wav: np.ndarray, sample_rate: int) -> float:
        mag, _ = self.net.signal_to_magphase(self._to_32k(wav, sample_rate))
        return float(self.net.decoder(mag[None])[0].clip(0.0, 1.0))
