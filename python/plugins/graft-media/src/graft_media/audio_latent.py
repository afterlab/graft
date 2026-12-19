"""Audio latent geometry: how many latent frames one second of audio takes and the shape of an empty latent, as the model family
registers them (`LatentLayout.audio_rate`, `channels`)."""

from __future__ import annotations

import math

from graft_core.family.registry import LatentLayout, find_family

CUSTOM = "custom"
FAMILIES = ("ltx2", "stable_audio")  # the families the nodes' arch list names


def audio_layout(arch: str) -> LatentLayout | None:
    """The audio latent of a family (the audio part of a joint audio-video one), None for one without."""
    spec = find_family(arch)
    if spec is None:
        return None
    layout = spec.layout(arch)
    layout = (layout.parts or {}).get("audio", layout)
    return layout if layout.audio_rate else None


def _layout(arch: str) -> LatentLayout:
    if arch not in FAMILIES:
        raise ValueError(f"unknown audio latent family {arch!r}; choose one of {[*FAMILIES, CUSTOM]}")
    layout = audio_layout(arch)
    if layout is None:
        raise ValueError(f"no plugin that is switched on brings the {arch!r} models: switch theirs on, or use arch custom")
    return layout


def empty_shape(arch: str, frames: int, batch: int = 1, channels: int = 0, features: int = 0) -> tuple[int, ...]:
    """`[B, C, L]`, for `custom` with `features` `[B, C, L, F]`."""
    if arch != CUSTOM:
        return batch, _layout(arch).channels, frames
    if channels <= 0:
        raise ValueError("custom needs the latent channel count above 0")
    return (batch, channels, frames) + ((features,) if features > 0 else ())


def rate_of(arch: str, custom: float = 0.0) -> float:
    """Latent frames per second."""
    if arch != CUSTOM:
        return float(_layout(arch).audio_rate or 0.0)
    if custom <= 0:
        raise ValueError("custom needs a latent rate above 0 frames per second")
    return float(custom)


def seconds_to_frames(arch: str, seconds: float, rounding: str = "round", custom: float = 0.0) -> int:
    x = seconds * rate_of(arch, custom)
    fn = {"round": round, "ceil": math.ceil, "floor": math.floor}.get(rounding)
    if fn is None:
        raise ValueError(f"rounding must be round, ceil or floor, got {rounding!r}")
    return max(int(fn(x)), 1 if seconds > 0 else 0)


def frames_to_seconds(arch: str, frames: int, custom: float = 0.0) -> float:
    return frames / rate_of(arch, custom)
