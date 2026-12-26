"""`Opaque<graft.core.cameras>`: the pinhole cameras of a set of frames, in one frame of reference.

Per frame (F of them): `viewmats [F, 4, 4]`, world to camera in OpenCV's convention (x right, y down, z forward), and
`intrinsics [F, 3, 3]` in pixels of frames `width` x `height`. `groups` are the frame counts of the videos the frames came
from, in order (they add up to F). `solved` marks the frames whose camera was solved (the others were placed between them).

Optional: `depth [F, h, w]` and `confidence [F, h, w]` on a grid of the frames' aspect (any size; the intrinsics scale to it),
and a seed point cloud `points [N, 3]` with `colors [N, 3]` (0..1) in the same frame of reference.

Producers: Solve cameras (graft.control, Depth Anything 3), Train splat (the refined cameras) and the splat camera renders
(graft.mesh3d). It crosses processes as named tensors plus JSON (no pickle).
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

KIND = "graft.core.cameras"


def _tensor(t: Any, shape: tuple[int | None, ...], what: str) -> torch.Tensor:
    t = torch.as_tensor(t).detach().to("cpu", torch.float32)
    if t.ndim != len(shape) or any(s is not None and s != d for s, d in zip(shape, t.shape)):
        want = ", ".join("N" if s is None else str(s) for s in shape)
        raise ValueError(f"cameras: {what} must be [{want}], got {tuple(t.shape)}")
    return t.contiguous()


@g.opaque(KIND)
class Cameras:
    """The cameras of F frames in one frame of reference: world-to-camera `viewmats [F, 4, 4]` (OpenCV axes) and `intrinsics [F, 3, 3]`
    in pixels of `width` x `height`, the videos' frame counts (`groups`), the solved frames, and optional depth, confidence and seed
    points (see the module)."""

    def __init__(self, viewmats: Any, intrinsics: Any, width: int, height: int, *, groups: list[int] | None = None,
                 solved: Any = None, depth: Any = None, confidence: Any = None, points: Any = None, colors: Any = None,
                 name: str = "cameras"):
        self.viewmats = _tensor(viewmats, (None, 4, 4), "viewmats")
        n = self.viewmats.shape[0]
        if n == 0:
            raise ValueError("cameras: there are no frames")
        self.intrinsics = _tensor(intrinsics, (n, 3, 3), "intrinsics")
        self.width, self.height = int(width), int(height)
        if self.width < 1 or self.height < 1:
            raise ValueError(f"cameras: the frame size must be positive, got {width} x {height}")
        self.groups = [n] if groups is None else [int(x) for x in groups]
        if sum(self.groups) != n or any(x < 1 for x in self.groups):
            raise ValueError(f"cameras: the groups {self.groups} must add up to the {n} frames")
        self.solved = torch.ones(n, dtype=torch.bool) if solved is None else torch.as_tensor(solved, dtype=torch.bool).reshape(n).clone()
        self.depth = None if depth is None else _tensor(depth, (n, None, None), "depth")
        self.confidence = None if confidence is None else _tensor(confidence, (n, None, None), "confidence")
        if self.confidence is not None and (self.depth is None or self.confidence.shape != self.depth.shape):
            raise ValueError("cameras: confidence needs a depth of the same size")
        self.points = None if points is None else _tensor(points, (None, 3), "points")
        self.colors = None if colors is None else _tensor(colors, (None, 3), "colors")
        if (self.points is None) != (self.colors is None) or (self.points is not None and len(self.points) != len(self.colors)):
            raise ValueError("cameras: points and colors come together, one colour per point")
        self.name = str(name)

    @property
    def count(self) -> int:
        return int(self.viewmats.shape[0])

    def centres(self) -> torch.Tensor:
        """Camera positions in the world, `[F, 3]`."""
        r, t = self.viewmats[:, :3, :3], self.viewmats[:, :3, 3]
        return -(r.transpose(1, 2) @ t[..., None])[..., 0]

    def group_of(self) -> torch.Tensor:
        """The group (video) index of every frame, `[F]`."""
        return torch.repeat_interleave(torch.arange(len(self.groups)), torch.tensor(self.groups))

    def scaled(self, width: int, height: int) -> torch.Tensor:
        """The intrinsics for frames of `width` x `height` (the same picture at another size)."""
        k = self.intrinsics.clone()
        k[:, 0] *= width / self.width
        k[:, 1] *= height / self.height
        return k

    def summary(self) -> str:
        parts = [f"{self.count} cameras ({int(self.solved.sum())} solved)", f"{self.width} x {self.height}"]
        if len(self.groups) > 1:
            parts.append(f"{len(self.groups)} videos")
        if self.points is not None:
            parts.append(f"{len(self.points)} points")
        return ", ".join(parts)

    def __repr__(self) -> str:
        return f"Cameras({self.summary()})"

    def to_bundle(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        tensors = {"viewmats": self.viewmats, "intrinsics": self.intrinsics, "solved": self.solved.to(torch.uint8)}
        for key in ("depth", "confidence", "points", "colors"):
            if getattr(self, key) is not None:
                tensors[key] = getattr(self, key)
        return tensors, {"width": self.width, "height": self.height, "groups": list(self.groups), "name": self.name}

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> "Cameras":
        try:
            return cls(tensors["viewmats"], tensors["intrinsics"], int(meta["width"]), int(meta["height"]), groups=meta.get("groups"),
                       solved=tensors.get("solved"), depth=tensors.get("depth"), confidence=tensors.get("confidence"),
                       points=tensors.get("points"), colors=tensors.get("colors"), name=str(meta.get("name", "cameras")))
        except (KeyError, TypeError) as exc:
            raise ValueError("cameras need viewmats and intrinsics tensors and width, height in the metadata") from exc
