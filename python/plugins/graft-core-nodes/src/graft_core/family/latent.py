"""Latent layout helpers: shapes and the frame / second counts a latent holds (`LatentLayout`)."""

from __future__ import annotations

import math
import re

from graft_core.family.registry import LatentLayout

_RULE = re.compile(r"^(\d+)n\+(\d+)$")


def frames_to_latents(layout: LatentLayout, frames: int) -> int:
    """Latent frames for `frames` pixel frames: an "an+b" rule maps a*n+b frames to n+1 latent frames; without a rule
    the temporal downscale is applied (rounded up)."""
    if layout.kind not in ("video", "av"):
        return 1
    m = _RULE.match(layout.frames_rule or "")
    if m:
        a, b = int(m[1]), int(m[2])
        return max(1, (max(frames, b) - b) // a + 1)
    return max(1, math.ceil(frames / max(1, layout.temporal)))


def latents_to_frames(layout: LatentLayout, latent_frames: int) -> int:
    m = _RULE.match(layout.frames_rule or "")
    if m:
        return int(m[1]) * (latent_frames - 1) + int(m[2])
    return latent_frames * max(1, layout.temporal)


def seconds_to_latents(layout: LatentLayout, seconds: float) -> int:
    if not layout.audio_rate:
        raise ValueError("this latent layout has no audio rate")
    return max(1, round(seconds * layout.audio_rate))


def latents_to_seconds(layout: LatentLayout, length: int) -> float:
    if not layout.audio_rate:
        raise ValueError("this latent layout has no audio rate")
    return length / layout.audio_rate


def shape_for(layout: LatentLayout, *, batch: int = 1, width: int = 0, height: int = 0, frames: int = 1,
              seconds: float = 0.0) -> tuple[int, ...]:
    """The `samples` shape of an empty latent: `[B, C, h, w]` image, `[B, C, T, h, w]` video, `[B, C, L]` audio.
    A joint "av" layout has one shape per part (`shapes_for`)."""
    if layout.kind == "image":
        return (batch, layout.channels, height // layout.spatial, width // layout.spatial)
    if layout.kind == "video":
        return (batch, layout.channels, frames_to_latents(layout, frames), height // layout.spatial, width // layout.spatial)
    if layout.kind == "audio":
        return (batch, layout.channels, seconds_to_latents(layout, seconds))
    raise ValueError("an av layout has one shape per part: use shapes_for")


def token_count(layout: LatentLayout, shape: tuple[int, ...]) -> int:
    """Tokens a family's network sees for a latent of `shape` (the flow shift's sequence length): the latent cells over
    the 2-D patch `pixel_multiple // spatial` (FLUX.1: 2x2, SDXL: 1), times the latent frames of a video latent; an
    audio latent's length."""
    if len(shape) == 3:
        return int(shape[-1])
    p = max(1, layout.pixel_multiple // max(1, layout.spatial))
    n = (int(shape[-2]) // p) * (int(shape[-1]) // p)
    return n * int(shape[2]) if len(shape) == 5 else n


def shapes_for(layout: LatentLayout, **size) -> dict[str, tuple[int, ...]]:
    if layout.kind != "av":
        return {"samples": shape_for(layout, **size)}
    return {name: shape_for(part, **size) for name, part in (layout.parts or {}).items()}
