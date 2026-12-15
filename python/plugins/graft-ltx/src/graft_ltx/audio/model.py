"""The LTX-2.5 audio VAE as a registry entry: stereo audio <-> `[B, 128, T]` latents (25 per second), decoded through the
vocoder and its bandwidth extension to 48 kHz stereo.

`[B, 128, T]` is the family's audio layout (`vae.layout.AUDIO`): what the empty latent, Join / Split audio-video latent, the
Sampler and the transformer hold. The autoencoder itself works on `[B, 8, T, 16]` (channels, time, mel bins); feature
`channel * 16 + mel` of a latent frame is the order the reference packs its audio tokens in (`[B, T, 128]`, the same values
with the last two axes swapped), so a latent needs no reordering on the way to the transformer.

The file holds the VAE (`audio_vae.*`), the vocoder and the bandwidth extension (`vocoder.*`). Latent normalisation is per
feature on the 128 values `channel * 16 + mel` of each frame.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.components.vae.registry import register_vae

from graft_ltx.audio import mel, vae as avae, vocoder as voc
from graft_ltx.common import assign, read_state
from graft_ltx.vae.layout import ARCH, AUDIO, MEL_RATE, SAMPLE_RATE

LOADER = "graft_ltx.audio_vae"
VAE_ID = "ltx2.audio"
STATS = ("audio_vae.per_channel_statistics.mean-of-means", "audio_vae.per_channel_statistics.std-of-means")


class LtxAudioVAE(nn.Module):
    def __init__(self, meta_config: dict[str, Any]):
        super().__init__()
        self.audio_vae = avae.AudioAE(avae.ddconfig(meta_config))
        self.vocoder = voc.VocoderWithBWE(voc.vocoder_config(meta_config))
        self.register_buffer("latents_mean", torch.zeros(128), persistent=False)
        self.register_buffer("latents_std", torch.ones(128), persistent=False)
        self.resampler: nn.Module | None = None  # x3 Hann resampler of the bandwidth extension (no weights)


def detect(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any] | None:
    if not all(k in shapes for k in (STATS[0], "audio_vae.decoder.conv_in.conv.weight", "vocoder.vocoder.conv_pre.weight")):
        return None
    return {"arch": ARCH, "latent_channels": int(shapes["audio_vae.decoder.conv_in.conv.weight"][1]),
            "can_encode": "audio_vae.encoder.conv_in.conv.weight" in shapes, "sample_rate": SAMPLE_RATE, "audio_channels": 2,
            "label": "LTX-2.5 audio VAE (stereo, 48 kHz vocoder)"}


@g.model_loader(LOADER)
def load(descriptor: dict[str, Any]) -> LtxAudioVAE:
    """Always float32 (the vocoder degrades audibly in bf16)."""
    state, meta = read_state(descriptor["path"], prefix="")
    stats = {k: state.pop(k) for k in STATS if k in state}
    with torch.device("meta"):
        module = LtxAudioVAE(meta["config"])
    module = assign(module, state, torch.float32, name=descriptor.get("name", "VAE"), what="LTX-2.5 audio VAE",
                    skip=("latents_mean", "latents_std"))
    module.latents_mean = stats[STATS[0]].float().reshape(-1)
    module.latents_std = stats[STATS[1]].float().reshape(-1)
    module.resampler = voc.Up1d(ratio=module.vocoder.out_rate // module.vocoder.in_rate, window="hann", persistent=False)
    return module.eval().requires_grad_(False)


def _patch(z: torch.Tensor) -> torch.Tensor:
    b, c, t, f = z.shape
    return z.permute(0, 2, 1, 3).reshape(b, t, c * f)


def _unpatch(x: torch.Tensor, c: int = 8) -> torch.Tensor:
    b, t, _ = x.shape
    return x.reshape(b, t, c, -1).permute(0, 2, 1, 3)


def _tokens(samples: torch.Tensor) -> torch.Tensor:
    """Family latents `[B, 128, T]` (or the autoencoder's own `[B, 8, T, 16]`) -> `[B, T, 128]`."""
    if samples.ndim == 3 and samples.shape[1] == AUDIO.channels:
        return samples.transpose(1, 2)
    if samples.ndim == 4 and samples.shape[1] * samples.shape[3] == AUDIO.channels:
        return _patch(samples)
    raise g.UserError(f"an LTX-2.5 audio latent is [B, {AUDIO.channels}, T], got {tuple(samples.shape)}")


def _stats(module: LtxAudioVAE, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return module.latents_mean.to(like.device).view(1, 1, -1), module.latents_std.to(like.device).view(1, 1, -1)


@torch.no_grad()
def encode(module: LtxAudioVAE, waveform: torch.Tensor, *, sample_rate: int | None = None, check: Callable | None = None,
           **_: Any) -> torch.Tensor:
    """Waveform `[B, C, S]` in -1..1 (mono is duplicated) at `sample_rate` (48 kHz by default) -> normalised latents `[B, 128, T]`."""
    dev = next(module.audio_vae.parameters()).device
    wave = waveform.to(dev, torch.float32)
    if wave.ndim == 2:
        wave = wave.unsqueeze(0)
    if wave.shape[1] == 1:
        wave = wave.expand(-1, 2, -1)
    if wave.shape[1] != 2:
        raise g.UserError(f"the LTX-2.5 audio VAE takes mono or stereo audio, got {wave.shape[1]} channels")
    rate = int(sample_rate or SAMPLE_RATE)
    if rate != MEL_RATE:
        from graft_core.audio.dsp import resample

        wave = resample(wave, rate, MEL_RATE)
    out = []
    for item in wave.split(1):
        z = module.audio_vae.encoder(mel.log_mel(item))
        m, s = _stats(module, z)
        out.append(((_patch(z) - m) / s).transpose(1, 2).contiguous())
        if check is not None:
            check()
    return torch.cat(out)


@torch.no_grad()
def decode(module: LtxAudioVAE, samples: torch.Tensor, *, check: Callable | None = None, **_: Any) -> torch.Tensor:
    """Normalised latents `[B, 128, T]` -> stereo waveform `[B, 2, (4T - 3) * 480]` at 48 kHz in -1..1."""
    dev = next(module.audio_vae.parameters()).device
    out = []
    for x in _tokens(samples.to(dev, torch.float32)).split(1):
        m, s = _stats(module, x)
        spec = module.audio_vae.decoder(_unpatch(x * s + m, module.audio_vae.z_channels))
        out.append(voc.run(module.vocoder, module.resampler.to(dev), spec))
        if check is not None:
            check()
    return torch.cat(out)


register_vae(VAE_ID, detect=detect, load=LOADER, encode=encode, decode=decode, layout=lambda arch: AUDIO)
