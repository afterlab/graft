"""Frame counts, latent frames and seconds of a video family (its `LatentLayout.frames_rule`).

Rules: `"an+b"` (Wan and Hunyuan `4n+1`, LTX `8n+1`): a*n+b pixel frames are n+1 latent frames; `"an+b->cn+d"`
(H3 `17n+5->5n+2`): a*n+b pixel frames are c*n+d latent frames. Without a rule the temporal downscale applies
(`temporal` frames per latent frame; 1 for image layouts). This is the one place that reads a rule; `graft_core.family.latent`
asks it.

- `valid_frames(layout, frames, mode)`: the nearest count the rule allows (down, up or nearest).
- `latent_frames` / `pixel_frames`: frames <-> latent frames; `valid_latents` for latent lengths (context windows).
- `latent_index(layout, frame)`: the latent frame a pixel frame index falls in (causal first frame: frame 0 alone).
- `frames_for_seconds` / `seconds_for_frames`: by the frame rate, rounded to the rule.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

_RULE = re.compile(r"^\s*(\d+)n\+(\d+)\s*(?:->\s*(\d+)n\+(\d+)\s*)?$")
MODES = ("down", "up", "nearest")


@dataclass(frozen=True)
class Rule:
    """a*n+b pixel frames <-> c*n+d latent frames, n >= 0."""

    a: int
    b: int
    c: int = 1
    d: int = 1


def parse_rule(text: str) -> Rule:
    """A frames rule written `an+b` or `an+b->cn+d`."""
    m = _RULE.match(text)
    if m is None:
        raise ValueError(f"frames rule {text!r} is neither 'an+b' nor 'an+b->cn+d'")
    a, b = int(m[1]), int(m[2])
    c, d = (int(m[3]), int(m[4])) if m[3] else (1, 1)
    if a < 1 or c < 1:
        raise ValueError(f"frames rule {text!r} needs a step of at least 1")
    return Rule(a, b, c, d)


def rule_of(layout: Any) -> Rule | None:
    """The layout's rule (a `Rule` is its own); a layout without one but with a temporal downscale t is t*n+t (t frames per
    latent frame); None for image layouts (one frame each)."""
    if isinstance(layout, Rule):
        return layout
    text = getattr(layout, "frames_rule", None) if layout is not None else None
    if text:
        return parse_rule(text)
    t = int(getattr(layout, "temporal", 1) or 1) if layout is not None else 1
    if getattr(layout, "kind", "image") in ("video", "av") and t > 1:
        return Rule(t, t, 1, 1)
    return None


def _n(value: int, step: int, base: int, mode: str) -> int:
    x = (value - base) / step
    if mode == "down":
        n = math.floor(x)
    elif mode == "up":
        n = math.ceil(x)
    elif mode == "nearest":
        n = math.floor(x + 0.5)
    else:
        raise ValueError(f"rounding must be one of {list(MODES)}, got {mode!r}")
    return max(0, n)


def valid_frames(layout: Any, frames: int, mode: str = "down") -> int:
    """The pixel frame count nearest `frames` that the family's rule (a `LatentLayout`'s, or a `Rule`) allows (at least the rule's smallest)."""
    rule = rule_of(layout)
    frames = max(1, int(frames))
    if rule is None:
        return frames
    return rule.a * _n(frames, rule.a, rule.b, mode) + rule.b


def latent_frames(layout: Any, frames: int) -> int:
    """Latent frames of `frames` pixel frames (rounded down to the rule first)."""
    rule = rule_of(layout)
    if rule is None:
        return max(1, int(frames)) if getattr(layout, "kind", "image") in ("video", "av") else 1
    return rule.c * _n(max(int(frames), rule.b), rule.a, rule.b, "down") + rule.d


def pixel_frames(layout: Any, latents: int) -> int:
    """Pixel frames that `latents` latent frames decode to (latents rounded down to the rule)."""
    rule = rule_of(layout)
    if rule is None:
        return max(1, int(latents))
    return rule.a * _n(max(int(latents), rule.d), rule.c, rule.d, "down") + rule.b


def valid_latents(layout: Any, latents: int, mode: str = "down") -> int:
    """The latent frame count nearest `latents` that the rule allows (any count for an+b rules)."""
    rule = rule_of(layout)
    if rule is None:
        return max(1, int(latents))
    return rule.c * _n(max(1, int(latents)), rule.c, rule.d, mode) + rule.d


def latent_index(layout: Any, frame: int) -> int:
    """The latent frame pixel frame `frame` (0-based) falls in. an+b: the first b frames are latent 0, then a frames
    per latent frame. an+b->cn+d: proportional (c latent frames per a pixel frames); a family maps its own guides
    exactly when it needs to (`graft_core.video.guides.register_guide_mapper`)."""
    frame = max(0, int(frame))
    rule = rule_of(layout)
    if rule is None:
        return frame if getattr(layout, "kind", "image") in ("video", "av") else 0
    if rule.c == 1:
        return 0 if frame < rule.b else (frame - rule.b) // rule.a + 1
    return frame * rule.c // rule.a


def frames_for_seconds(layout: Any, seconds: float, fps: float, mode: str = "nearest") -> int:
    if fps <= 0:
        raise ValueError("fps must be above 0")
    return valid_frames(layout, max(1, round(float(seconds) * float(fps))), mode)


def seconds_for_frames(frames: int, fps: float) -> float:
    if fps <= 0:
        raise ValueError("fps must be above 0")
    return int(frames) / float(fps)
