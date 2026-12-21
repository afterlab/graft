"""Marching cubes over the sparse SDF samples (the release's `direct3d/utils/sparse_mc.py`, MIT; see SOURCE.md), with
Graft's own case table (`graft_3d.hunyuan3d.mcubes`).

Each token holds the SDF values of its 8^3 voxels. A cell is meshed when all eight of its corner samples exist and their
signs differ (the SDF is negative inside); a vertex sits on each crossed edge, shared between cells through the pair of
samples it joins, placed by linear interpolation. Vertices are in the unit cube [-0.5, 0.5]^3 of the grid.
"""

from __future__ import annotations

import torch

from graft_3d.hunyuan3d.mcubes import CORNERS, EDGES, table

CELLS = 1 << 17  # cell origins looked up at once


def sparse_marching_cubes(sdf: torch.Tensor, coords: torch.Tensor, resolution: int, patch: int, level: float = 0.0
                          ) -> tuple[torch.Tensor, torch.Tensor]:
    """`sdf [N, patch^3]` of the patches at `coords [N, 3]` -> vertices `[V, 3]` (float32) and faces `[F, 3]` (long),
    wound counter-clockwise seen from outside."""
    device = sdf.device
    if coords.shape[0] == 0:
        raise ValueError("the sparse SDF is empty")
    r = int(resolution)
    i = torch.arange(patch**3, device=device)
    local = torch.stack([i // patch**2, i // patch % patch, i % patch], dim=1)  # [p^3, 3]
    points = (coords.long().to(device) * patch)[:, None] + local[None]  # [N, p^3, 3]
    valid = ((points >= 0) & (points < r - 1)).all(dim=-1)
    keys = (points[..., 0] * r + points[..., 1]) * r + points[..., 2]
    keys, order = keys[valid].sort()
    if keys.numel() == 0:
        raise ValueError("no SDF sample falls inside the grid")
    values = sdf.float().reshape(valid.shape)[valid][order] - float(level)
    del points, valid, order
    offsets = torch.tensor([(cx * r + cy) * r + cz for cx, cy, cz in CORNERS], device=device)
    bits = 2 ** torch.arange(8, device=device)
    cubes, cases = [], []
    for origin in keys.split(CELLS):
        corner = origin[:, None] + offsets
        index = torch.searchsorted(keys, corner).clamp_(max=keys.numel() - 1)
        case = ((values[index] < 0).long() * bits).sum(dim=1)
        active = (case != 0) & (case != 255) & (keys[index] == corner).all(dim=1)
        cubes.append(index[active])
        cases.append(case[active])
    cubes, cases = torch.cat(cubes), torch.cat(cases)
    if cubes.shape[0] == 0:
        raise ValueError("no surface crosses the marching cubes level")
    tri = table().to(device)[cases]  # [C, T, 3] edge ids, -1 padded
    keep = tri[..., 0] >= 0
    cell = torch.arange(cubes.shape[0], device=device)[:, None].expand(-1, tri.shape[1])[keep]
    edges = tri[keep]  # [F, 3]
    ends = torch.tensor([(a, b) for a, b, _ in EDGES], device=device)[edges]  # [F, 3, 2] corner numbers
    samples = cubes[cell[:, None, None], ends]  # [F, 3, 2] sample indices
    n = keys.numel()
    pair = samples.amin(dim=-1) * n + samples.amax(dim=-1)
    unique, faces = torch.unique(pair.reshape(-1), return_inverse=True)
    a, b = unique // n, unique % n

    def position(s: torch.Tensor) -> torch.Tensor:
        k = keys[s]
        return torch.stack([k // (r * r), k // r % r, k % r], dim=1).float()

    t = values[a] / (values[a] - values[b])
    vertices = torch.lerp(position(a), position(b), t[:, None]) / (r - 1) - 0.5
    faces = faces.reshape(-1, 3)
    good = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return vertices, faces[good]
