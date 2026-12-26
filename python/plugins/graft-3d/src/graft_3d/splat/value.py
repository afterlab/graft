"""`Opaque<graft.mesh3d.splat>`: a set of 3D Gaussians as 3DGS stores them.

Per Gaussian (N of them), all float32: `means [N, 3]`; `scales [N, 3]`, the log of the standard deviations along the Gaussian's
own axes; `quats [N, 4]`, unit rotation quaternions w, x, y, z; `opacities [N]`, the logit of the opacity; `sh0 [N, 3]`, the
degree-0 spherical harmonic (the colour is `0.2820948 * sh0 + 0.5` seen from anywhere); `shN [N, K, 3]`, the higher bands
(K = 0, 3, 8 or 15 for SH degree 0 to 3), coefficient by coefficient with the colour channel innermost.

Metadata: `axes`, the convention of the coordinates (`opencv`: x right, y down, z forward, as 3DGS training on COLMAP cameras and
Apple Sharp write them; `opengl`: x right, y up, z back, as SPZ stores them); `up`, the unit vector that points up in the scene
(`[0, -1, 0]` for OpenCV, `[0, 1, 0]` for OpenGL unless the producer knows better); `antialiased`, whether the Gaussians were
trained with the 2D filter's opacity compensation (Mip-Splatting style; renderers then scale opacity by it); `name`.

It crosses processes as named tensors plus JSON (no pickle).
"""

from __future__ import annotations

import math
from typing import Any

import graft as g
import torch

KIND = "graft.mesh3d.splat"
MIME = "model/x-gaussian-splat"
AXES = ("opencv", "opengl")
DEFAULT_UP = {"opencv": (0.0, -1.0, 0.0), "opengl": (0.0, 1.0, 0.0)}
SH_REST = {0: 0, 1: 3, 2: 8, 3: 15}
# How far from 1 a quaternion's length may be and still count as a unit one (kept as stored, so files round-trip bit for bit).
UNIT_TOLERANCE = 1e-6
# The share of the Gaussians at either end of each axis that framing leaves out (floaters far away from the scene).
FRAME_TAIL = 0.02


def _float(t: Any, shape: tuple[int | None, ...], what: str) -> torch.Tensor:
    t = torch.as_tensor(t).detach().to("cpu", torch.float32)
    if t.ndim != len(shape) or any(s is not None and s != d for s, d in zip(shape, t.shape)):
        want = ", ".join("N" if s is None else str(s) for s in shape)
        raise ValueError(f"splat: {what} must be [{want}], got {tuple(t.shape)}")
    return t.contiguous()


def unit_quats(q: torch.Tensor) -> torch.Tensor:
    """`q` with every quaternion of unit length; those already within UNIT_TOLERANCE of it are kept as they are."""
    norm = q.norm(dim=1, keepdim=True)
    if bool(((norm - 1).abs() <= UNIT_TOLERANCE).all()):
        return q
    if bool((norm == 0).any()):
        raise ValueError("splat: a rotation quaternion is zero")
    fix = (norm - 1).abs() > UNIT_TOLERANCE
    return torch.where(fix, q / norm, q)


def _up(up: Any, axes: str) -> tuple[float, float, float]:
    v = DEFAULT_UP[axes] if up is None else tuple(float(x) for x in up)
    n = math.sqrt(sum(x * x for x in v)) if len(v) == 3 else 0.0
    if not n or not all(math.isfinite(x) for x in v):
        raise ValueError(f"splat: up must be a non-zero vector of three numbers, got {up!r}")
    if abs(n - 1) > UNIT_TOLERANCE:
        v = tuple(x / n for x in v)
    # Stored as float32, as the files keep it.
    return tuple(float(torch.tensor(x, dtype=torch.float32)) for x in v)  # type: ignore[return-value]


@g.opaque(KIND)
class Splat:
    def __init__(self, means: Any, scales: Any, quats: Any, opacities: Any, sh0: Any, shN: Any = None, *, axes: str = "opencv",
                 up: Any = None, antialiased: bool = False, name: str = "splat"):
        self.means = _float(means, (None, 3), "means")
        n = self.means.shape[0]
        self.scales = _float(scales, (n, 3), "scales")
        self.quats = unit_quats(_float(quats, (n, 4), "quats"))
        self.opacities = _float(opacities, (n,), "opacities")
        self.sh0 = _float(sh0, (n, 3), "sh0")
        shN = torch.zeros(n, 0, 3) if shN is None else torch.as_tensor(shN)
        self.shN = _float(shN, (n, None, 3), "shN")
        if self.shN.shape[1] not in SH_REST.values():
            raise ValueError(f"splat: shN must hold 0, 3, 8 or 15 coefficients (SH degree 0 to 3), got {self.shN.shape[1]}")
        if axes not in AXES:
            raise ValueError(f"splat: axes must be one of {list(AXES)}, got {axes!r}")
        self.axes, self.up = axes, _up(up, axes)
        self.antialiased, self.name = bool(antialiased), str(name)

    @property
    def count(self) -> int:
        return int(self.means.shape[0])

    @property
    def sh_degree(self) -> int:
        return {v: k for k, v in SH_REST.items()}[int(self.shN.shape[1])]

    def colors(self) -> torch.Tensor:
        """The view-independent colour of every Gaussian, RGB 0..1 (the degree-0 band)."""
        return (0.28209479177387814 * self.sh0 + 0.5).clamp(0, 1)

    def frame(self) -> tuple[torch.Tensor, float]:
        """The centre and radius a camera frames: the box of the Gaussians' centres without FRAME_TAIL of them at either end of
        each axis (the Rust viewer frames the same way)."""
        if self.count == 0:
            return torch.zeros(3), 1.0
        s = self.means.sort(dim=0).values
        lo = (self.count - 1) * int(FRAME_TAIL * 100) // 100
        a, b = s[lo], s[self.count - 1 - lo]
        radius = float((b - a).norm()) / 2
        return (a + b) / 2, radius if radius > 0 else 1.0

    def with_axes(self, axes: str) -> "Splat":
        """The same scene in the other convention: OpenCV and OpenGL differ by a half turn about x (y and z change sign), which also
        turns the rotations, the up vector and the odd spherical harmonic bands."""
        if axes not in AXES:
            raise ValueError(f"splat: axes must be one of {list(AXES)}, got {axes!r}")
        if axes == self.axes:
            return self
        flip = torch.tensor([1.0, -1.0, -1.0])
        q = self.quats * torch.tensor([1.0, 1.0, -1.0, -1.0])
        shN = self.shN * sh_signs(1.0, -1.0, -1.0, self.shN.shape[1])[None, :, None]
        return Splat(self.means * flip, self.scales, q, self.opacities, self.sh0, shN, axes=axes,
                     up=[u * f for u, f in zip(self.up, (1.0, -1.0, -1.0))], antialiased=self.antialiased, name=self.name)

    def subset(self, keep: torch.Tensor) -> "Splat":
        return Splat(self.means[keep], self.scales[keep], self.quats[keep], self.opacities[keep], self.sh0[keep], self.shN[keep],
                     axes=self.axes, up=self.up, antialiased=self.antialiased, name=self.name)

    def summary(self) -> str:
        return f"{self.count} Gaussians, SH degree {self.sh_degree}, {self.axes} axes" + (", antialiased" if self.antialiased else "")

    def __repr__(self) -> str:
        from graft_3d.mesh.mesh import digest

        return f"Splat({self.summary()}, {digest(*self.to_bundle())})"

    def to_bundle(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        tensors = {"means": self.means, "scales": self.scales, "quats": self.quats, "opacities": self.opacities, "sh0": self.sh0,
                   "shN": self.shN}
        return tensors, {"axes": self.axes, "up": list(self.up), "antialiased": self.antialiased, "name": self.name}

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> "Splat":
        return cls(tensors["means"], tensors["scales"], tensors["quats"], tensors["opacities"], tensors["sh0"], tensors.get("shN"),
                   axes=str(meta.get("axes", "opencv")), up=meta.get("up"), antialiased=bool(meta.get("antialiased", False)),
                   name=str(meta.get("name", "splat")))


def sh_signs(sx: float, sy: float, sz: float, k: int) -> torch.Tensor:
    """The sign each of the first `k` higher spherical harmonic coefficients takes when the axes are flipped by (sx, sy, sz): the
    product of the flips of the axes that appear to an odd power in its basis function (3DGS order: y, z, x; xy, yz, 3z²-1, xz,
    x²-y²; y(3x²-y²), xyz, y(5z²-1), z(5z²-3), x(5z²-1), z(x²-y²), x(x²-3y²))."""
    signs = [sy, sz, sx, sx * sy, sy * sz, 1.0, sx * sz, 1.0, sy, sx * sy * sz, sy, sz, sx, sz, sx]
    return torch.tensor(signs[:k], dtype=torch.float32)
