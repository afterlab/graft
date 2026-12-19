"""`Opaque<graft.mesh3d.voxels>`: the occupied cells of a cubic grid, and their blocky surface as a `Mesh`.

`coords [N, 3]` int32 cell indices (x, y, z) in `0..resolution-1`; the grid spans the unit cube `[-0.5, 0.5]^3`. `up` is the
axis that points up: z in the TRELLIS frame, y in Pixal3D's (its front view looks along -z, as glTF's). Optional per-cell `colors [N, 3]` (0..1). `drawn` counts the noise values the sampling stages behind
these cells took from their seed: the next stage draws after them, so equal seeds never give two stages the same noise.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_3d.mesh.mesh import Mesh, digest

KIND = "graft.mesh3d.voxels"


@g.opaque(KIND)
class Voxels:
    def __init__(self, coords: torch.Tensor, resolution: int, colors: torch.Tensor | None = None, up: str = "z", drawn: int = 0):
        coords = torch.as_tensor(coords).detach().to("cpu", torch.int32)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError(f"voxels: coords must be [N, 3], got {tuple(coords.shape)}")
        if coords.numel() and (int(coords.min()) < 0 or int(coords.max()) >= resolution):
            raise ValueError(f"voxels: a coordinate lies outside 0..{resolution - 1}")
        self.coords, self.resolution, self.up, self.drawn = coords.contiguous(), int(resolution), up, int(drawn)
        self.colors = None if colors is None else torch.as_tensor(colors).detach().to("cpu", torch.float32).reshape(-1, 3)

    def __len__(self) -> int:
        return int(self.coords.shape[0])

    def __repr__(self) -> str:
        return f"Voxels({len(self)} of {self.resolution}^3, {digest(*self.to_bundle())})"

    def to_bundle(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        tensors = {"coords": self.coords}
        if self.colors is not None:
            tensors["colors"] = self.colors
        return tensors, {"resolution": self.resolution, "up": self.up, "drawn": self.drawn}

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> "Voxels":
        return cls(tensors["coords"], int(meta["resolution"]), tensors.get("colors"), str(meta.get("up", "z")), int(meta.get("drawn", 0)))


def _quads() -> list[tuple[int, int, list[tuple[int, int, int]]]]:
    """(axis, sign, corner offsets) of the six cube faces, wound counter-clockwise seen from outside."""
    out = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for sign in (1, -1):
            corners = []
            uv = [(0, 0), (1, 0), (1, 1), (0, 1)] if sign > 0 else [(0, 0), (0, 1), (1, 1), (1, 0)]
            for cu, cv in uv:
                c = [0, 0, 0]
                c[axis] = 1 if sign > 0 else 0
                c[u], c[v] = cu, cv
                corners.append(tuple(c))
            out.append((axis, sign, corners))
    return out


def voxel_mesh(voxels: Voxels) -> Mesh:
    """The exposed cube faces of every occupied cell (4 vertices per face, flat normals)."""
    r = voxels.resolution
    c = voxels.coords.long()
    if c.shape[0] == 0:
        return Mesh(torch.zeros(0, 3), torch.zeros(0, 3, dtype=torch.long), up=voxels.up, name="voxels")
    grid = torch.zeros(r + 2, r + 2, r + 2, dtype=torch.bool)
    grid[c[:, 0] + 1, c[:, 1] + 1, c[:, 2] + 1] = True
    verts, normals, colors, faces = [], [], [], []
    count = 0
    for axis, sign, corners in _quads():
        n = c.clone()
        n[:, axis] += sign
        exposed = ~grid[n[:, 0] + 1, n[:, 1] + 1, n[:, 2] + 1]
        cells = c[exposed]
        if cells.shape[0] == 0:
            continue
        offs = torch.tensor(corners, dtype=torch.float32)  # [4, 3]
        quad = (cells[:, None, :].float() + offs[None]) / r - 0.5  # [Q, 4, 3]
        q = quad.shape[0]
        verts.append(quad.reshape(-1, 3))
        nrm = torch.zeros(3)
        nrm[axis] = float(sign)
        normals.append(nrm.expand(q * 4, 3))
        if voxels.colors is not None:
            colors.append(voxels.colors[exposed].repeat_interleave(4, dim=0))
        base = count + torch.arange(q)[:, None] * 4
        faces.append(torch.cat([base + torch.tensor([0, 1, 2]), base + torch.tensor([0, 2, 3])], dim=0))
        count += q * 4
    return Mesh(torch.cat(verts), torch.cat(faces), normals=torch.cat(normals), colors=torch.cat(colors) if colors else None,
                up=voxels.up, name="voxels")
