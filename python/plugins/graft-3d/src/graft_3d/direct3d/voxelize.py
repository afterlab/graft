"""Voxelisation of the coarse mesh into occupied patches, in torch (the release's CUDA kernel
`third_party/voxelization/src/voxel_kernel.cu` and `direct3d/utils/voxelization.py`, MIT; see SOURCE.md).

The mesh is centred on its bounding box and scaled so its longest side is 1.9, then halved into the cube [-0.5, 0.5]^3 of a
`dim`^3 grid whose voxel i spans [i, i + 1] / (dim - 1) - 0.5. A voxel is on when a triangle meets it (separating-axis
test, touching counts), as the kernel decides it; here each triangle is first split until its edges are shorter than a
voxel, so every piece has at most 3 x 3 x 3 voxels to test and no dense grid is needed. Each voxel on marks its patch and
the patches of its +1 neighbours on every axis (the release's dilation). If more patches than `max_tokens` are on,
the mesh shrinks by 1 % and is voxelised again, as in the release.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from itertools import product

import torch

PIECES = 1 << 18  # triangles split and tested at once
_OFFSETS = torch.tensor(list(product(range(3), repeat=3)))


def pieces(tris: torch.Tensor, longest: float, limit: int = PIECES) -> Iterator[torch.Tensor]:
    """Triangles `[T, 3, 3]` split in four at their edge midpoints until no edge is `longest` or longer, given out in
    batches of at most `limit` (depth first, so a few large triangles never fill the memory)."""
    stack = [tris[i : i + limit] for i in range(0, tris.shape[0], limit)][::-1]
    while stack:
        t = stack.pop()
        e = torch.stack([(t[:, 1] - t[:, 0]).norm(dim=1), (t[:, 2] - t[:, 1]).norm(dim=1), (t[:, 0] - t[:, 2]).norm(dim=1)], 1)
        small = e.amax(dim=1) < longest
        if bool(small.any()):
            yield t[small]
        big = t[~small]
        if big.shape[0] == 0:
            continue
        a, b, c = big[:, 0], big[:, 1], big[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        children = torch.cat([torch.stack(s, 1) for s in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
        stack += [children[i : i + limit] for i in range(0, children.shape[0], limit)][::-1]


def _overlaps(tri: torch.Tensor, centre: torch.Tensor, half: float) -> torch.Tensor:
    """Separating-axis test of triangles `[M, 3, 3]` against axis-aligned cubes (centres `[M, 3]`, half size `half`)."""
    v = tri - centre[:, None]
    e = [v[:, 1] - v[:, 0], v[:, 2] - v[:, 1], v[:, 0] - v[:, 2]]
    axes = [torch.eye(3, device=tri.device).expand(tri.shape[0], 3, 3)[:, i] for i in range(3)]
    axes.append(torch.linalg.cross(e[0], e[1]))
    for k in range(3):
        unit = torch.zeros(3, device=tri.device)
        unit[k] = 1.0
        axes += [torch.linalg.cross(unit.expand_as(ed), ed) for ed in e]
    hit = torch.ones(tri.shape[0], dtype=torch.bool, device=tri.device)
    for axis in axes:
        p = (v * axis[:, None]).sum(dim=-1)
        r = half * axis.abs().sum(dim=-1)
        zero = (axis == 0).all(dim=-1)
        hit &= zero | ~((p.amin(dim=1) > r) | (p.amax(dim=1) < -r))
    return hit


def surface_voxels(vertices: torch.Tensor, faces: torch.Tensor, dim: int) -> torch.Tensor:
    """Sorted linear indices (x dim^2 + y dim + z) of the voxels of a `dim`^3 grid over [-0.5, 0.5]^3 that the mesh meets."""
    scale = dim - 1
    g = (vertices.float() + 0.5) * scale  # grid units: voxel i spans [i, i + 1]
    tris = g[faces.long()]
    found = []
    offsets = _OFFSETS.to(tris.device)
    for t in pieces(tris, 1.0):
        lo = torch.ceil(t.amin(dim=1)).long() - 1
        hi = torch.floor(t.amax(dim=1)).long()
        cells = lo[:, None] + offsets[None]  # [M, 27, 3]
        ok = (cells <= hi[:, None]).all(-1) & (cells >= 0).all(-1) & (cells <= dim - 1).all(-1)
        which, slot = ok.nonzero(as_tuple=True)
        cand = cells[which, slot]
        hit = _overlaps(t[which], cand.float() + 0.5, 0.5)
        cand = cand[hit]
        found.append(torch.unique((cand[:, 0] * dim + cand[:, 1]) * dim + cand[:, 2]))
    if not found:
        return torch.zeros(0, dtype=torch.long, device=vertices.device)
    return torch.unique(torch.cat(found))


def voxelize(vertices: torch.Tensor, faces: torch.Tensor, dim: int, patch: int) -> torch.Tensor:
    """Occupied patch coordinates `[N, 3]` (sorted, x major) of a mesh in the unit cube's frame (vertices already halved)."""
    keys = surface_voxels(vertices, faces, dim)
    p = torch.stack([keys // (dim * dim), keys // dim % dim, keys % dim], dim=1)
    grid = dim // patch
    lo = p // patch
    hi = (p + 1).clamp_(max=dim - 1) // patch
    marks = [(xs[:, 0] * grid + ys[:, 1]) * grid + zs[:, 2] for xs, ys, zs in product((lo, hi), repeat=3)]
    occupied = torch.unique(torch.cat(marks))
    return torch.stack([occupied // (grid * grid), occupied // grid % grid, occupied % grid], dim=1)


def mesh_patches(vertices: torch.Tensor, faces: torch.Tensor, resolution: int, patch: int, max_tokens: int,
                 log: Callable[[str], None] | None = None) -> tuple[torch.Tensor, float]:
    """The release's `mesh_patches`: patch coordinates of the centred mesh at `resolution`, shrunk until at most
    `max_tokens` remain. Returns the coordinates and the scale used."""
    low, high = vertices.amin(dim=0), vertices.amax(dim=0)
    extent = float((high - low).max())
    if extent <= 0:
        raise ValueError("the coarse mesh has zero extent")
    centred = (vertices.float() - (low + high) / 2) * (1.9 / extent)
    scale = 1.0
    while True:
        coords = voxelize(centred * scale * 0.5, faces, resolution, patch)
        if coords.shape[0] == 0:
            raise ValueError(f"no occupied patches at resolution {resolution}")
        if coords.shape[0] <= max_tokens:
            return coords, scale
        if scale < 1 / (resolution - 1):
            raise ValueError(f"at resolution {resolution} the mesh needs at least {coords.shape[0]} tokens")
        if log is not None:
            log(f"{coords.shape[0]} patches at scale {scale:.3f} exceed max_tokens {max_tokens}; shrinking the mesh by 1 %")
        scale *= 0.99
