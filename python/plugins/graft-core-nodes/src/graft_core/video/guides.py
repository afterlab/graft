"""Frame guides: pictures placed at frames of a clip, for a video family to condition on.

A guide is `(media, frame_index, strength, role)`: `media` is one or more frames (an Image batch `[n, H, W, 3]`,
consecutive from `frame_index`), `frame_index` a pixel frame of the clip (negative counts from the end: -1 is the last
frame), `strength` 0..1 and `role` one of `keyframe` (the clip passes through this picture there: first / last frame,
in-between keyframes), `reference` (identity or style shown to the model, not a frame of the clip) or `control`
(a control frame, e.g. pose or depth, at that frame). The `FrameGuide` node appends one guide to a
`FrameGuides` list (`Opaque<graft.core.frame_guides>`).

A family turns the list into its own conditioning: `map_guides(arch, guides, frames)` resolves the indexes against
the clip length and the family's frames rule (`MappedGuide`: pixel frame, latent frame, latent frames covered) and
hands them to the family's mapper (`register_guide_mapper(family, fn)`); without one it returns a `GuideMap`, which
context windows cut per window (`GuideMap.window`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import graft as g
import torch

from graft_core import owners
from graft_core.family.registry import LatentLayout, find_family
from graft_core.video import frames as vf

FRAME_GUIDES = "graft.core.frame_guides"
ROLES = ("keyframe", "reference", "control")


@dataclass(frozen=True)
class Guide:
    pixels: torch.Tensor  # [n, H, W, C] float 0..1
    frame_index: int
    strength: float = 1.0
    role: str = "keyframe"


@g.opaque(FRAME_GUIDES)
@dataclass(frozen=True)
class FrameGuides:
    """An ordered list of guides; crosses processes as one tensor per guide plus JSON."""

    items: tuple[Guide, ...] = ()

    def add(self, guide: Guide) -> "FrameGuides":
        if guide.role not in ROLES:
            raise g.UserError(f"role must be one of {list(ROLES)}, got {guide.role!r}")
        if guide.pixels.ndim != 4 or guide.pixels.shape[0] < 1:
            raise g.UserError(f"a guide's media must be frames [n, H, W, C], got {tuple(guide.pixels.shape)}")
        return FrameGuides((*self.items, guide))

    def to_bundle(self) -> tuple[dict[str, Any], dict[str, Any]]:
        tensors = {f"media.{i}": item.pixels.contiguous() for i, item in enumerate(self.items)}
        meta = {"items": [{"frame_index": int(i.frame_index), "strength": float(i.strength), "role": i.role} for i in self.items]}
        return tensors, meta

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> "FrameGuides":
        try:
            items = tuple(Guide(tensors[f"media.{n}"], int(m["frame_index"]), float(m["strength"]), str(m["role"]))
                          for n, m in enumerate(meta["items"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("frame guides need media.<n> tensors and items [{frame_index, strength, role}]") from exc
        return cls(items)


@dataclass(frozen=True)
class MappedGuide:
    """One guide placed in a clip, as a family's mapper gets it. Graft makes it; read its fields by name, a later version can have more."""

    pixels: torch.Tensor  # the frames of the guide inside the clip
    frame: int  # first pixel frame (resolved, 0-based)
    latent: int  # latent frame of `frame`
    latent_frames: int  # latent frames the media covers
    strength: float  # 0..1
    role: str  # keyframe | reference (frame 0, no frames covered) | control


def _layout(arch: str | None):
    family = find_family(arch) if arch else None
    layout = family.layout(arch) if family is not None else None
    if layout is not None and layout.kind == "av":
        layout = (layout.parts or {}).get("video", layout)
    return layout


def resolve(guides: FrameGuides | None, frames: int, layout=None) -> list[MappedGuide]:
    """The guides against a clip of `frames` pixel frames: negative indexes from the end, media past the end cut,
    an index outside the clip refused; references keep frame 0 and cover no frames."""
    out: list[MappedGuide] = []
    for n, item in enumerate((guides.items if guides is not None else ())):
        if item.role == "reference":
            out.append(MappedGuide(item.pixels, 0, 0, 0, float(item.strength), item.role))
            continue
        f = int(item.frame_index) + (frames if item.frame_index < 0 else 0)
        if not 0 <= f < frames:
            raise g.UserError(f"frame guide {n + 1}: frame {item.frame_index} is outside the clip of {frames} frames")
        pixels = item.pixels[: frames - f]
        first, last = vf.latent_index(layout, f), vf.latent_index(layout, f + pixels.shape[0] - 1)
        out.append(MappedGuide(pixels, f, first, last - first + 1, float(item.strength), item.role))
    return out


@dataclass(frozen=True)
class GuideMap:
    """What `map_guides` gives for a family without a mapper: the guides placed in the clip. An extra of a conditioning that has a
    `window(frames)` method like this one is cut per context window."""

    guides: tuple[MappedGuide, ...]
    latents: int  # latent frames of the clip

    def window(self, frames: list[int]) -> "GuideMap":
        """The guides inside a context window of these latent frames, renumbered to the window (references always stay)."""
        where = {f: i for i, f in enumerate(frames)}
        kept = []
        for m in self.guides:
            if m.role == "reference":
                kept.append(m)
            elif m.latent in where:
                span = 1
                while span < m.latent_frames and m.latent + span in where and where[m.latent + span] == where[m.latent] + span:
                    span += 1
                kept.append(replace(m, latent=where[m.latent], latent_frames=span))
        return GuideMap(tuple(kept), len(frames))


_MAPPERS: dict[str, Callable[..., Any]] = {}


def register_guide_mapper(family: str, fn: Callable[[list[MappedGuide], LatentLayout | None, int], Any]) -> None:
    """`fn(guides, layout, frames)` turns the guides of a clip of `frames` pixel frames into the family's conditioning. `layout` is the
    family's latent layout (of the picture part for a joint latent). What `map_guides` is given by name comes after these by name."""
    owners.claim("guide mapper", str(family), same=_MAPPERS.get(str(family)) is fn)
    _MAPPERS[str(family)] = fn


def map_guides(arch: str, guides: FrameGuides | None, frames: int, **kw: Any) -> Any:
    """The family's mapping of `guides` for a clip of `frames` pixel frames (module docstring)."""
    layout = _layout(arch)
    resolved = resolve(guides, frames, layout)
    family = find_family(arch)
    fn = _MAPPERS.get(family.arch) if family is not None else None
    if fn is not None:
        return fn(resolved, layout, frames, **kw)
    return GuideMap(tuple(resolved), vf.latent_frames(layout, frames) if layout is not None else frames)
