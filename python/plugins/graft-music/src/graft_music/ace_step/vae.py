"""ACE-Step 1.5 audio VAE (Oobleck: 48 kHz stereo, 64-channel latents at 25 frames per second, hop 1920), served
through the core VAE registry so `LoadVAE`, `VAEEncodeAudio` and `VAEDecodeAudio` handle it without naming ACE-Step.

The network is diffusers' `AutoencoderOobleck` (Apache-2.0). Two key layouts load: the diffusers one of the
ACE-Music repo (`encoder.block.N.res_unitM.*`) and the stable-audio-tools one of the Comfy-Org single file
(`encoder.layers.N.layers.M.layers.K.*`), mapped name by name. Latents are used as the VAE gives them (no scale or
shift), as upstream.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import graft as g
import torch

VAE_ID = "ace_step"
LOADER = "graft_music.ace_step_vae"
SAMPLE_RATE = 48000
HOP = 1920
CHANNELS = 64
CONFIG = {"audio_channels": 2, "channel_multiples": [1, 2, 4, 8, 16], "decoder_channels": 128, "decoder_input_channels": 64,
          "downsampling_ratios": [2, 4, 4, 6, 10], "encoder_hidden_size": 128, "sampling_rate": SAMPLE_RATE}
DECODE_CHUNK, DECODE_OVERLAP = 1024, 64  # latent frames per decode window and the context discarded on each side
ENCODE_CHUNK, ENCODE_OVERLAP = 30 * SAMPLE_RATE, 2 * SAMPLE_RATE

_RES = {"0": "snake1", "1": "conv1", "2": "snake2", "3": "conv2"}


def _sat_to_diffusers(key: str) -> str:
    """One stable-audio-tools Oobleck key -> the diffusers name (the Comfy-Org file uses the former)."""
    m = re.match(r"(encoder|decoder)\.layers\.(\d+)\.(.*)", key)
    if not m:
        return key
    side, i, rest = m.group(1), int(m.group(2)), m.group(3)
    if i == 0:
        return f"{side}.conv1.{rest}"
    if i == 6:
        return f"{side}.snake1.{rest}"
    if i == 7:
        return f"{side}.conv2.{rest}"
    block = f"{side}.block.{i - 1}"
    m2 = re.match(r"layers\.(\d+)\.(.*)", rest)
    if not m2:
        return key
    j, tail = int(m2.group(1)), m2.group(2)
    res_first = 0 if side == "encoder" else 2  # encoder blocks: 3 res units then snake + conv; decoder: snake + conv_t then 3
    if res_first <= j < res_first + 3:
        m3 = re.match(r"layers\.(\d+)\.(.*)", tail)
        if m3:
            return f"{block}.res_unit{j - res_first + 1}.{_RES[m3.group(1)]}.{m3.group(2)}"
        return key
    own = j - (3 if side == "encoder" else 0)
    name = {0: "snake1", 1: "conv1" if side == "encoder" else "conv_t1"}.get(own)
    return f"{block}.{name}.{tail}" if name else key


def remap(state: dict[str, Any]) -> dict[str, Any]:
    """Either layout -> diffusers names; Snake `alpha` / `beta` vectors become `[1, C, 1]`."""
    if not any(k.startswith(("encoder.layers.", "decoder.layers.")) for k in state):
        return state
    out = {}
    for k, v in state.items():
        nk = _sat_to_diffusers(k)
        if nk.endswith((".alpha", ".beta")) and len(getattr(v, "shape", ())) == 1:
            v = v.reshape(1, -1, 1) if hasattr(v, "reshape") else v
        out[nk] = v
    return out


def remap_shapes(shapes: dict[str, tuple[int, ...]]) -> dict[str, tuple[int, ...]]:
    if not any(k.startswith(("encoder.layers.", "decoder.layers.")) for k in shapes):
        return shapes
    out = {}
    for k, s in shapes.items():
        nk = _sat_to_diffusers(k)
        out[nk] = (1, s[0], 1) if nk.endswith((".alpha", ".beta")) and len(s) == 1 else s
    return out


def config(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any]:
    """The diffusers config of the file (shapes in diffusers names): widths from the convolutions."""
    cfg = dict(CONFIG)
    hidden = shapes["encoder.conv1.weight_v"][0]
    blocks = sorted({int(k.split(".")[2]) for k in shapes if k.startswith("encoder.block.")})
    mult = [1] + [shapes[f"encoder.block.{b}.conv1.weight_v"][0] // hidden for b in blocks]
    ratios = [shapes[f"encoder.block.{b}.conv1.weight_v"][2] // 2 for b in blocks]
    cfg.update(encoder_hidden_size=hidden, channel_multiples=mult[1:], downsampling_ratios=ratios,
               decoder_input_channels=shapes["decoder.conv1.weight_v"][1], decoder_channels=shapes["decoder.conv2.weight_v"][1],
               audio_channels=shapes["encoder.conv1.weight_v"][1])
    return cfg


def detect(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any] | None:
    s = remap_shapes(shapes)
    need = ("encoder.conv1.weight_v", "encoder.conv2.weight_v", "decoder.conv1.weight_v", "decoder.conv2.weight_v",
            "decoder.block.0.conv_t1.weight_v")
    if not all(k in s for k in need):
        return None
    cfg = config(s)
    if cfg["decoder_input_channels"] != CHANNELS or list(cfg["downsampling_ratios"]) != CONFIG["downsampling_ratios"] \
            or cfg["audio_channels"] != 2:
        return None  # another Oobleck (Stable Audio: hop 2048; YuE2: other strides at the same hop); not this family's
    if s["encoder.conv2.weight_v"][0] != 2 * cfg["decoder_input_channels"]:
        raise ValueError("an ACE-Step VAE whose encoder does not output mean and scale for every latent channel")
    return {"arch": "ace_step", "latent_channels": CHANNELS, "can_encode": True, "sample_rate": SAMPLE_RATE, "audio_channels": 2,
            "label": "ACE-Step 1.5 audio VAE (Oobleck, stereo, 48 kHz)"}


def _windows(total: int, chunk: int, overlap: int):
    """Overlap-discard windows: (read start, read end, keep start, keep end) covering 0..total."""
    if total <= chunk:
        yield 0, total, 0, total
        return
    step = chunk - 2 * overlap
    start = 0
    while start < total:
        end = min(start + step, total)
        a, b = max(0, start - overlap), min(total, end + overlap)
        yield a, b, start - a, end - a
        start = end


def encode_mean(module, waveform: torch.Tensor, *, check: Callable | None = None, sample: bool = True,
                generator: torch.Generator | None = None) -> torch.Tensor:
    """Stereo waveform `[B, 2, S]` at 48 kHz -> latents `[B, 64, S / 1920]` (a posterior sample with a fixed generator
    when `sample`, as upstream samples; else its mean), in 30 s windows with 2 s discarded on each side."""
    dev, dt = next(module.parameters()).device, next(module.parameters()).dtype
    out = []
    for item in waveform.split(1):
        parts = []
        total = item.shape[-1]
        for a, b, ka, kb in _windows(total, ENCODE_CHUNK, ENCODE_OVERLAP):
            dist = module.encode(item[..., a:b].to(dev, dt)).latent_dist
            z = dist.sample(generator) if sample else dist.mean
            lo, hi = ka // HOP, -(-kb // HOP) if kb < (b - a) else z.shape[-1]
            parts.append(z[..., lo:hi])
            if check is not None:
                check()
        out.append(torch.cat(parts, dim=-1))
    return torch.cat(out).float()


def encode(module, waveform: torch.Tensor, *, sample_rate: int | None = None, check: Callable | None = None, **_: Any) -> torch.Tensor:
    wave = waveform if waveform.ndim == 3 else waveform.unsqueeze(0)
    if wave.shape[1] == 1:
        wave = wave.expand(-1, 2, -1)
    if sample_rate and int(sample_rate) != SAMPLE_RATE:
        from graft_core.audio.dsp import resample

        wave = resample(wave.float(), int(sample_rate), SAMPLE_RATE)
    gen = torch.Generator(device=next(module.parameters()).device).manual_seed(0)
    return encode_mean(module, wave.clamp(-1.0, 1.0), check=check, generator=gen)


def decode(module, samples: torch.Tensor, *, check: Callable | None = None, **_: Any) -> torch.Tensor:
    """Latents `[B, 64, L]` -> stereo waveform `[B, 2, L * 1920]` at 48 kHz, in windows of 1024 latent frames with
    64 discarded on each side."""
    dev, dt = next(module.parameters()).device, next(module.parameters()).dtype
    out = []
    for z in samples.split(1):
        parts = []
        for a, b, ka, kb in _windows(z.shape[-1], DECODE_CHUNK, DECODE_OVERLAP):
            w = module.decode(z[..., a:b].to(dev, dt)).sample
            parts.append(w[..., ka * HOP: kb * HOP].float())
            if check is not None:
                check()
        out.append(torch.cat(parts, dim=-1))
    return torch.cat(out)


def build(cfg: dict[str, Any]):
    from diffusers import AutoencoderOobleck

    return AutoencoderOobleck(**{k: v for k, v in cfg.items() if not k.startswith("_")})


@g.model_loader(LOADER)
def load(descriptor: dict[str, Any]):
    from graft_core.loading.state_dict import open_state_dict, select_prefix
    from graft_core.sdxl.loaders import VAE_PREFIXES

    state = remap(select_prefix(open_state_dict(descriptor["path"]), VAE_PREFIXES))
    cfg = config({k: tuple(v.shape) for k, v in state.items()})
    with torch.device("meta"):
        module = build(cfg)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(str(descriptor.get("dtype")), torch.float32)
    missing, unexpected = module.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise g.ModelLoadError(f"{descriptor.get('name', 'VAE')}: not an ACE-Step VAE layout "
                               f"({len(missing)} missing, {len(unexpected)} unexpected tensors, e.g. {(missing or unexpected)[:3]})")
    return module.to(dtype).eval().requires_grad_(False)
