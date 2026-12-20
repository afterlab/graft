"""The SAME autoencoder (Stable Audio 3) in the core VAE registry: 44.1 kHz stereo <-> 256-channel latents at 4096x (10.77 per
second), so `LoadVAE`, `VAEEncodeAudio` and `VAEDecodeAudio` handle it. Inside a Stable Audio 3 checkpoint it sits under
`pretransform.model.`; the standalone file has the names without the prefix. Latents are used as the autoencoder gives them
(the bottleneck normalises them).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import graft as g
import torch

from graft_music.stable_audio3 import same

VAE_ID = "stable_audio3"
ARCH = "stable_audio"  # the id Empty audio latent stores for this 4096x autoencoder
LOADER = "graft_music.stable_audio3_vae"
SAMPLE_RATE = same.SAMPLE_RATE
RATIO = same.RATIO
CHANNELS = same.CHANNELS
PREFIXES = ("pretransform.model.", "first_stage_model.", "vae.", "")


def prefix_of(keys) -> str | None:
    for p in PREFIXES:
        if p + "bottleneck.running_std" in keys and p + "encoder.layers.0.transformers.0.self_attn.to_qkv.weight" in keys:
            return p
    return None


def detect(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any] | None:
    p = prefix_of(shapes)
    if p is None:
        return None
    try:
        cfg = same.config_from_shapes(shapes, p)
    except KeyError:
        return None
    if cfg["latent_dim"] != CHANNELS:
        return None
    large = bool(cfg["window"])
    return {"arch": ARCH, "latent_channels": CHANNELS, "can_encode": True, "sample_rate": SAMPLE_RATE, "audio_channels": 2,
            "prefix": p, "label": f"Stable Audio 3 SAME ({'large' if large else 'small'}, stereo, 44.1 kHz)"}


def encode(module, waveform: torch.Tensor, *, sample_rate: int | None = None, check: Callable | None = None, **_: Any) -> torch.Tensor:
    """Stereo waveform `[B, 2, S]` (or `[2, S]`) -> latents `[B, 256, ceil(S / 4096)]`."""
    wave = waveform if waveform.ndim == 3 else waveform.unsqueeze(0)
    if wave.shape[1] == 1:
        wave = wave.expand(-1, 2, -1)
    if sample_rate and int(sample_rate) != SAMPLE_RATE:
        from graft_core.toolkit.audio import resample_sinc as resample

        wave = resample(wave.float(), int(sample_rate), SAMPLE_RATE)
    pad = (-wave.shape[-1]) % RATIO
    if pad:
        wave = torch.nn.functional.pad(wave, (0, pad))
    return module.encode(wave.clamp(-1.0, 1.0).to(g.module_device(module), next(module.parameters()).dtype), check=check).float()


def decode(module, samples: torch.Tensor, *, check: Callable | None = None, seed: int = 0, **_: Any) -> torch.Tensor:
    """Latents `[B, 256, L]` -> stereo waveform `[B, 2, L * 4096]` at 44.1 kHz."""
    return module.decode(samples.to(g.module_device(module), next(module.parameters()).dtype), seed=seed, check=check).float()


@g.model_loader(LOADER)
def load(descriptor: dict[str, Any]):
    from graft_core.toolkit.weights import open_state_dict

    state = open_state_dict(descriptor["path"])
    p = prefix_of(state)
    if p is None:
        raise g.ModelLoadError(f"{descriptor.get('name', 'VAE')}: not a Stable Audio 3 SAME autoencoder")
    state = {k[len(p):]: v for k, v in state.items() if k.startswith(p)}
    cfg = same.config_from_shapes({k: tuple(v.shape) for k, v in state.items()})
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(str(descriptor.get("dtype")), torch.float32)
    try:
        return same.build(cfg, state, dtype)
    except ValueError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', 'VAE')}: {err}") from err
