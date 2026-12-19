"""`Opaque<graft.mesh3d.ovoxel>`: a TRELLIS.2 O-Voxel, the decoded form of a structured latent, and its surface as a `Mesh`.

The shape part (from the shape decoder) is, for every occupied cell `coords [M, 3]` of a `resolution`^3 grid spanning the
unit cube `[-0.5, 0.5]^3` (`up` names the axis that points up, see `Voxels`): its flexible-dual-grid vertex `dual [M, 3]` (position inside the cell, in cell units,
may reach half a cell outside), which of its three positive edges the surface crosses `intersected [M, 3]`, and the
quad split weight `split [M, 1]`. It also keeps the latent's cells and the shape decoder's subdivision masks, which the
texture decoder follows. The texture part (from the texture decoder) is `attrs [M, 6]` on the same cells, 0..1:
base colour (3, sRGB), metallic, roughness, alpha.

`dual_grid_mesh` is the release's flexible-dual-grid extraction (o-voxel `flexible_dual_grid_to_mesh`, MIT): every
crossed edge joins the vertices of the four cells around it into a quad, split along the diagonal with the larger product
of split weights. Hole filling, simplification, UV unwrap and texture baking are the mesh post-process's.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_3d.mesh.mesh import Mesh, digest
from graft_3d.trellis2.sc_vae import PBR_LAYOUT
from graft_3d.trellis2.sparse import CellIndex

KIND = "graft.mesh3d.ovoxel"

# The four cells around each cell's positive x, y and z edge (o-voxel's edge_neighbor_voxel_offset).
EDGE_CELLS = torch.tensor([
    [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
    [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
    [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],
], dtype=torch.long)
SPLIT_02 = torch.tensor([0, 1, 2, 0, 2, 3])
SPLIT_13 = torch.tensor([0, 1, 3, 3, 1, 2])


def _cpu(t: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor | None:
    return None if t is None else torch.as_tensor(t).detach().to("cpu", dtype).contiguous()


@g.opaque(KIND)
class OVoxel:
    def __init__(self, coords: torch.Tensor, resolution: int, dual: torch.Tensor, intersected: torch.Tensor, split: torch.Tensor, *,
                 attrs: torch.Tensor | None = None, latent_coords: torch.Tensor | None = None, subdivisions: list[torch.Tensor] | None = None,
                 up: str = "z"):
        self.coords = _cpu(coords, torch.int32)
        m = self.coords.shape[0]
        self.resolution, self.up = int(resolution), up
        self.dual = _cpu(dual, torch.float32)
        self.intersected = _cpu(intersected, torch.bool)
        self.split = _cpu(split, torch.float32).reshape(m, 1)
        self.attrs = _cpu(attrs, torch.float32)
        self.latent_coords = _cpu(latent_coords, torch.int32)
        self.subdivisions = [_cpu(s, torch.bool) for s in (subdivisions or [])]
        if self.coords.ndim != 2 or self.coords.shape[1] != 3 or self.dual.shape != (m, 3) or self.intersected.shape != (m, 3):
            raise ValueError(f"O-Voxel: coords {tuple(self.coords.shape)}, dual {tuple(self.dual.shape)} and intersected "
                             f"{tuple(self.intersected.shape)} do not fit")
        if self.attrs is not None and self.attrs.shape != (m, 6):
            raise ValueError(f"O-Voxel: attrs must be [{m}, 6], got {tuple(self.attrs.shape)}")

    def __len__(self) -> int:
        return int(self.coords.shape[0])

    def __repr__(self) -> str:
        what = "shape + PBR" if self.attrs is not None else "shape"
        return f"OVoxel({what}, {len(self)} cells of {self.resolution}^3, {digest(*self.to_bundle())})"

    def with_attrs(self, attrs: torch.Tensor) -> "OVoxel":
        return OVoxel(self.coords, self.resolution, self.dual, self.intersected, self.split, attrs=attrs, latent_coords=self.latent_coords,
                      subdivisions=self.subdivisions, up=self.up)

    def to_bundle(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        t = {"coords": self.coords, "dual": self.dual, "intersected": self.intersected.to(torch.uint8), "split": self.split}
        if self.attrs is not None:
            t["attrs"] = self.attrs
        if self.latent_coords is not None:
            t["latent_coords"] = self.latent_coords
        for i, s in enumerate(self.subdivisions):
            t[f"sub{i}"] = s.to(torch.uint8)
        return t, {"resolution": self.resolution, "levels": len(self.subdivisions), "up": self.up}

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> "OVoxel":
        subs = [tensors[f"sub{i}"].to(torch.bool) for i in range(int(meta.get("levels", 0)))]
        return cls(tensors["coords"], int(meta["resolution"]), tensors["dual"], tensors["intersected"].to(torch.bool), tensors["split"],
                   attrs=tensors.get("attrs"), latent_coords=tensors.get("latent_coords"), subdivisions=subs,
                   up=str(meta.get("up", "z")))


def dual_grid_mesh(ov: OVoxel, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Vertices `[M, 3]` (one per cell, unit cube) and faces `[F, 3]` of the O-Voxel's surface (unused vertices kept)."""
    coords = ov.coords.to(device).long()
    m = coords.shape[0]
    verts = (coords.float() + ov.dual.to(device)) / ov.resolution - 0.5
    if m == 0:
        return verts.cpu(), torch.zeros(0, 3, dtype=torch.long)
    around = coords[:, None, None, :] + EDGE_CELLS.to(device)[None]  # [M, 3, 4, 3]
    around = around[ov.intersected.to(device)]  # [Q, 4, 3]
    quads = CellIndex(coords)(around)
    quads = quads[(quads >= 0).all(dim=1)]
    w = ov.split.to(device)[quads, 0]  # [L, 4]
    pick = (w[:, 0] * w[:, 2] > w[:, 1] * w[:, 3])[:, None]
    faces = torch.where(pick, quads[:, SPLIT_02.to(device)], quads[:, SPLIT_13.to(device)]).reshape(-1, 3)
    return verts.cpu(), faces.cpu()


def _linear(srgb: torch.Tensor) -> torch.Tensor:
    s = srgb.clamp(0, 1)
    return torch.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def to_mesh(ov: OVoxel, device: torch.device | str = "cpu") -> Mesh:
    """The surface as a `Mesh` without unused vertices; with PBR attributes, the base colour (linear) and alpha become
    vertex colours and metallic / roughness vertex attributes."""
    verts, faces = dual_grid_mesh(ov, device)
    used = torch.unique(faces.reshape(-1)) if faces.numel() else torch.zeros(0, dtype=torch.long)
    remap = torch.full((verts.shape[0],), -1, dtype=torch.long)
    remap[used] = torch.arange(used.shape[0])
    colors, attributes = None, None
    if ov.attrs is not None:
        a = ov.attrs[used].clamp(0, 1)
        (c0, c1), (a0, a1) = PBR_LAYOUT["base_color"], PBR_LAYOUT["alpha"]
        colors = torch.cat([_linear(a[:, c0:c1]), a[:, a0:a1]], dim=1)
        attributes = {name: a[:, s:e] for name, (s, e) in PBR_LAYOUT.items() if name in ("metallic", "roughness")}
    return Mesh(verts[used], remap[faces], colors=colors, attributes=attributes, up=ov.up, name="trellis2")
