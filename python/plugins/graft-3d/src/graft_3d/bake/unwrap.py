"""UV unwrap through xatlas (MIT): chart segmentation, parameterisation and packing into one atlas."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Unwrap:
    """An atlas for a mesh. UVs are on their own index buffer: face ``f`` corner ``k`` uses ``uvs[uv_faces[f, k]]``.

    ``vmap`` [T] names the mesh vertex each UV vertex came from, so ``vmap[uv_faces] == faces`` and
    ``split(vertices)`` gives a mesh with one index buffer (what glTF and OBJ-with-one-index writers need).
    """

    uvs: torch.Tensor  # [T, 2] float in [0, 1], v up
    uv_faces: torch.Tensor  # [F, 3] long, same face order as the input
    vmap: torch.Tensor  # [T] long
    charts: int
    utilization: float

    def split(self, *attrs: torch.Tensor) -> list[torch.Tensor]:
        """Per-vertex attributes (positions, normals, ...) re-indexed to the UV vertices; faces become ``uv_faces``."""
        return [a[self.vmap.to(a.device)] for a in attrs]


def uv_unwrap(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    *,
    resolution: int = 1024,
    padding: int = 4,
    normals: torch.Tensor | None = None,
    max_chart_area: float = 0.0,
    max_iterations: int = 1,
    brute_force: bool = False,
) -> Unwrap:
    """Unwrap a triangle mesh into one UV atlas for a ``resolution`` x ``resolution`` texture.

    ``padding`` is the gap between charts in texels at that resolution (the room ``pad_seams`` grows into).
    ``max_iterations`` > 1 and ``brute_force`` trade time for tighter charts and packing. Runs on CPU; the
    result follows the device of ``vertices``.
    """
    try:
        import xatlas
    except ImportError as e:  # pragma: no cover - the pack depends on it
        raise RuntimeError("UV unwrap needs the 'xatlas' package (pip install xatlas)") from e

    device = vertices.device
    faces = faces.long()
    pos = np.ascontiguousarray(vertices.detach().float().cpu().numpy(), dtype=np.float32)
    idx = np.ascontiguousarray(faces.detach().cpu().numpy(), dtype=np.uint32)
    nrm = None
    if normals is not None:
        nrm = np.ascontiguousarray(normals.detach().float().cpu().numpy(), dtype=np.float32)

    atlas = xatlas.Atlas()
    atlas.add_mesh(pos, idx, nrm)
    chart = xatlas.ChartOptions()
    chart.max_iterations = int(max_iterations)
    if max_chart_area > 0:
        chart.max_chart_area = float(max_chart_area)
    pack = xatlas.PackOptions()
    pack.resolution = int(resolution)
    pack.padding = int(padding)
    pack.bilinear = True
    pack.bruteForce = bool(brute_force)
    atlas.generate(chart, pack)

    vmap, uv_idx, uvs = atlas.get_mesh(0)
    vmap = torch.from_numpy(vmap.astype(np.int64))
    uv_idx = torch.from_numpy(uv_idx.astype(np.int64)).view(-1, 3)
    if uv_idx.shape[0] != faces.shape[0] or not torch.equal(vmap[uv_idx], faces.cpu()):
        raise RuntimeError("xatlas changed the face list (degenerate or duplicate faces?); clean the mesh first")
    uvs = torch.from_numpy(np.asarray(uvs, dtype=np.float32))
    return Unwrap(
        uvs=uvs.to(device),
        uv_faces=uv_idx.to(device),
        vmap=vmap.to(device),
        charts=int(atlas.chart_count),
        utilization=float(np.mean(atlas.utilization)) if np.size(atlas.utilization) else 0.0,
    )
