"""Audio latent geometry: how many latent frames one second of audio takes, per model family.
Rates come from the model code (see the family package); add a row when a family lands."""

from __future__ import annotations

import math

# arch id -> latent frames per second of audio
LATENTS_PER_SECOND: dict[str, float] = {
    "ltx2": 25.0,  # mel hop 160 at 16 kHz, 4x time downsampling
    "stable_audio": 44100 / 4096,  # 4096x autoencoder at 44.1 kHz
}


# arch id -> (latent channels, features per frame or None for a [B, C, L] latent)
LATENT_SHAPES: dict[str, tuple[int, int | None]] = {
    "ltx2": (128, None),  # 8 channels x 16 mel bins of each frame -> [B, 128, L], as the joint audio-video latent holds it
    "stable_audio": (256, None),  # [B, 256, L]
}


def empty_shape(arch: str, frames: int, batch: int = 1, channels: int = 0, features: int = 0) -> tuple[int, ...]:
    if arch == "custom":
        if channels <= 0:
            raise ValueError("custom needs the latent channel count above 0")
        return (batch, channels, frames) + ((features,) if features > 0 else ())
    if arch not in LATENT_SHAPES:
        raise ValueError(f"unknown audio latent family {arch!r}; choose one of {[*LATENT_SHAPES, 'custom']}")
    c, f = LATENT_SHAPES[arch]
    return (batch, c, frames) + ((f,) if f else ())


def rate_of(arch: str, custom: float = 0.0) -> float:
    if arch == "custom":
        if custom <= 0:
            raise ValueError("custom needs a latent rate above 0 frames per second")
        return float(custom)
    if arch not in LATENTS_PER_SECOND:
        raise ValueError(f"unknown audio latent family {arch!r}; choose one of {[*LATENTS_PER_SECOND, 'custom']}")
    return LATENTS_PER_SECOND[arch]


def seconds_to_frames(arch: str, seconds: float, rounding: str = "round", custom: float = 0.0) -> int:
    x = seconds * rate_of(arch, custom)
    fn = {"round": round, "ceil": math.ceil, "floor": math.floor}.get(rounding)
    if fn is None:
        raise ValueError(f"rounding must be round, ceil or floor, got {rounding!r}")
    return max(int(fn(x)), 1 if seconds > 0 else 0)


def frames_to_seconds(arch: str, frames: int, custom: float = 0.0) -> float:
    return frames / rate_of(arch, custom)
