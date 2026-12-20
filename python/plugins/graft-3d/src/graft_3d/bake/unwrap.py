"""UV unwrap into one atlas: xatlas (MIT) for ordinary surfaces, and a box projection for shredded ones.

xatlas holds the interpreter for as long as it works, so it runs in a process of its own: the caller stays responsive, can
stop it, and can give it a time limit. It also gets very slow on surfaces made of thousands of loose sheets (fur, hair,
leaves): `box_unwrap` takes those in seconds, with more and simpler charts.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from graft_3d.mesh.clean import connected, unique_edges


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
    check: Callable[[], None] | None = None,
    limit: float | None = None,
) -> Unwrap:
    """Unwrap a triangle mesh into one UV atlas for a ``resolution`` x ``resolution`` texture.

    ``padding`` is the gap between charts in texels at that resolution (the room ``pad_seams`` grows into).
    ``max_iterations`` > 1 and ``brute_force`` trade time for tighter charts and packing. Runs on CPU, in a
    process of its own; the result follows the device of ``vertices``. ``check`` is called while it works and may raise to stop
    it; after ``limit`` seconds it is stopped with a TimeoutError.
    """
    device = vertices.device
    faces = faces.long()
    given = {"pos": vertices.detach().float().cpu().numpy(), "idx": faces.detach().cpu().numpy().astype(np.uint32)}
    if normals is not None:
        given["nrm"] = normals.detach().float().cpu().numpy()
    options = np.array([max_iterations, max_chart_area, resolution, padding, brute_force], dtype=np.float64)
    # Windows lets go of a stopped process's files a moment later: what stays of the folder is no reason to fail, or to hide a cancel.
    with tempfile.TemporaryDirectory(prefix="graft-unwrap-", ignore_cleanup_errors=True) as folder:
        np.savez(Path(folder) / "in.npz", options=options, **given)
        _child(folder, check, limit)
        with np.load(Path(folder) / "out.npz") as out:
            vmap, uv_idx, uvs, (charts, utilization) = out["vmap"], out["idx"], out["uvs"], out["stats"].tolist()
    vmap = torch.from_numpy(vmap.astype(np.int64))
    uv_idx = torch.from_numpy(uv_idx.astype(np.int64)).view(-1, 3)
    if uv_idx.shape[0] != faces.shape[0] or not torch.equal(vmap[uv_idx], faces.cpu()):
        raise RuntimeError("xatlas changed the face list (degenerate or duplicate faces?); clean the mesh first")
    uvs = torch.from_numpy(np.asarray(uvs, dtype=np.float32))
    return Unwrap(uvs=uvs.to(device), uv_faces=uv_idx.to(device), vmap=vmap.to(device), charts=int(charts), utilization=float(utilization))


def _child(folder: str, check: Callable[[], None] | None, limit: float | None) -> None:
    """Run xatlas on ``folder/in.npz`` in another process (``_xatlas.py``) until it has written ``out.npz``."""
    log = Path(folder) / "log.txt"
    start = time.monotonic()
    with log.open("wb") as sink:
        proc = subprocess.Popen([sys.executable, "-P", "-s", str(Path(__file__).with_name("_xatlas.py")), folder], stdin=subprocess.DEVNULL,
                                stdout=sink, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            while True:
                try:
                    code = proc.wait(0.1)
                    break
                except subprocess.TimeoutExpired:
                    if check is not None:
                        check()
                    if limit is not None and time.monotonic() - start > limit:
                        raise TimeoutError(f"the UV unwrap took more than {limit:.0f} s") from None
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if code != 0:
        raise RuntimeError(f"the UV unwrap failed (exit code {code}): {log.read_text(encoding='utf-8', errors='replace')[-800:]}")


def box_unwrap(vertices: torch.Tensor, faces: torch.Tensor, *, resolution: int = 1024, padding: int = 2) -> Unwrap:
    """Unwrap by box projection: neighbouring faces that look along the same one of the six axis directions are one chart, seen
    straight from there, and the charts are packed in rows. Fast for any number of loose sheets. A chart that folds over itself
    along its own direction shares texels with itself. Follows the device of ``vertices``."""
    device, faces = vertices.device, faces.long()
    v, n = vertices.float(), faces.shape[0]
    p = v[faces]
    normal = F.normalize(torch.linalg.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]).double(), dim=1)
    _, corner_edge, counts = unique_edges(faces, v.shape[0])
    edge = corner_edge.reshape(-1)
    shared = torch.nonzero(counts[edge] == 2).squeeze(1)
    one, two = (shared[torch.argsort(edge[shared], stable=True)].view(-1, 2) // 3).unbind(1)
    smooth = normal
    for _ in range(4):  # neighbours agree on a direction, so a rough surface does not fall into single faces
        smooth = F.normalize(smooth.index_add(0, one, smooth[two]).index_add(0, two, smooth[one]), dim=1)
    facing = torch.cat([smooth, -smooth], dim=1).argmax(dim=1)
    seen = torch.cat([normal, -normal], dim=1)
    facing = torch.where(seen.gather(1, facing[:, None])[:, 0] > 0.3, facing, seen.argmax(dim=1))
    joined = facing[one] == facing[two]
    _, chart = torch.unique(connected(one[joined], two[joined], n), return_inverse=True)
    charts = int(chart.max()) + 1
    # One UV vertex for every vertex of every chart.
    keys, uv_faces = torch.unique(chart[:, None] * v.shape[0] + faces, return_inverse=True)
    of, vmap = keys // v.shape[0], keys % v.shape[0]
    side = torch.zeros(charts, dtype=torch.long, device=device)
    side[chart] = facing
    axis, back = side[of] % 3, side[of] >= 3
    q = v[vmap]
    uv = torch.stack([q.gather(1, (axis[:, None] + k) % 3)[:, 0] for k in (1, 2)], dim=1)
    uv[:, 0] = torch.where(back, -uv[:, 0], uv[:, 0])  # seen from the other side, so that charts are not mirrored
    lo = torch.full((charts, 2), float("inf"), device=device).scatter_reduce_(0, of[:, None].expand(-1, 2), uv, "amin")
    hi = torch.full((charts, 2), float("-inf"), device=device).scatter_reduce_(0, of[:, None].expand(-1, 2), uv, "amax")
    uv, extent = uv - lo[of], hi - lo
    turn = extent[:, 1] > extent[:, 0]  # lay every chart down: rows are packed by height
    uv = torch.where(turn[of][:, None], torch.stack([uv[:, 1], extent[of, 0] - uv[:, 0]], dim=1), uv)
    extent = torch.where(turn[:, None], extent.flip(1), extent)
    size = extent.double().cpu().numpy()

    def cells(scale: float) -> np.ndarray:
        return np.ceil(np.maximum(size * scale, 1.5)) + padding

    low, high, best = 0.0, 2.0 * resolution / max(float(size.max()), 1e-12), None
    for _ in range(24):
        scale = 0.5 * (low + high)
        placed = _rows(cells(scale), resolution - padding)
        low, high, best = (scale, high, (scale, placed)) if placed is not None else (low, scale, best)
    if best is None:
        raise RuntimeError(f"{charts} charts do not fit a {resolution} px texture; raise the texture size or lower the face count")
    scale, corner = best
    grow = torch.from_numpy(np.maximum(size * scale, 1.5) / np.maximum(size, 1e-12)).to(device)  # nothing smaller than a texel or two
    uvs = (uv.double() * grow[of] + torch.from_numpy(corner).to(device)[of] + padding) / resolution
    return Unwrap(uvs=uvs.float(), uv_faces=uv_faces, vmap=vmap, charts=charts, utilization=float(size.prod(axis=1).sum() * scale**2 / resolution**2))


def _rows(cell: np.ndarray, width: int) -> np.ndarray | None:
    """Corners of the boxes ``cell`` [N, 2] packed in rows of ``width``, tallest first; None when they do not fit a square."""
    if cell[:, 0].max() > width:
        return None
    order = np.argsort(-cell[:, 1], kind="stable")
    wide, tall = cell[order, 0], cell[order, 1]
    ends = np.cumsum(wide)
    corner = np.empty_like(cell)
    start, y = 0, 0.0
    while start < len(order):
        before = ends[start] - wide[start]
        stop = max(start + 1, int(np.searchsorted(ends, before + width, side="right")))
        corner[order[start:stop], 0] = ends[start:stop] - wide[start:stop] - before
        corner[order[start:stop], 1] = y
        y += tall[start]
        if y > width:
            return None
        start = stop
    return corner
