"""Marching cubes in torch, with the case table built here (no table copied from anywhere).

The table is derived per corner configuration: on each cube face the crossed edges are joined (on a face with four
crossings the inside corners are cut off one by one, which only depends on that face's corners, so neighbouring cubes
agree and the surface is closed), the segments are chained into loops, each loop is fanned into triangles and oriented
so its normal points from the inside (value > level) to the outside. Vertices are shared through a global edge id and
placed by linear interpolation along their edge.
"""

from __future__ import annotations

from functools import lru_cache

import torch

CORNERS = [(i & 1, (i >> 1) & 1, (i >> 2) & 1) for i in range(8)]
EDGES = [(a, a | (1 << d), d) for d in range(3) for a in range(8) if not a & (1 << d)]  # (corner a, corner b, axis)


def _faces() -> list[list[int]]:
    faces = []
    for d in range(3):
        u, v = [x for x in range(3) if x != d]
        for s in (0, 1):
            cyc = [(0, 0), (1, 0), (1, 1), (0, 1)]
            faces.append([(s << d) | (a << u) | (b << v) for a, b in cyc])
    return faces


def _edge_of(a: int, b: int) -> int:
    lo, hi = min(a, b), max(a, b)
    return next(i for i, (x, y, _) in enumerate(EDGES) if (x, y) == (lo, hi))


def _mid(e: int) -> tuple[float, float, float]:
    a, b, _ = EDGES[e]
    return tuple((CORNERS[a][k] + CORNERS[b][k]) / 2 for k in range(3))  # type: ignore[return-value]


def _gradient(inside: list[bool], p: tuple[float, float, float]) -> tuple[float, float, float]:
    """Gradient at p of the trilinear interpolation of +1 (inside) / -1 (outside) corner values."""
    g = [0.0, 0.0, 0.0]
    for i, (cx, cy, cz) in enumerate(CORNERS):
        s = 1.0 if inside[i] else -1.0
        w = [p[0] if cx else 1 - p[0], p[1] if cy else 1 - p[1], p[2] if cz else 1 - p[2]]
        dw = [1 if cx else -1, 1 if cy else -1, 1 if cz else -1]
        g[0] += s * dw[0] * w[1] * w[2]
        g[1] += s * w[0] * dw[1] * w[2]
        g[2] += s * w[0] * w[1] * dw[2]
    return g[0], g[1], g[2]


def _case(m: int) -> list[tuple[int, int, int]]:
    inside = [bool(m >> i & 1) for i in range(8)]
    links: dict[int, list[int]] = {}
    for face in _faces():
        crossed = [k for k in range(4) if inside[face[k]] != inside[face[(k + 1) % 4]]]
        if len(crossed) == 2:
            pairs = [tuple(crossed)]
        elif len(crossed) == 4:  # inside corners are opposite: cut each one off
            pairs = [((k - 1) % 4, k) for k in range(4) if inside[face[k]]]
        else:
            pairs = []
        for ka, kb in pairs:
            ea = _edge_of(face[ka], face[(ka + 1) % 4])
            eb = _edge_of(face[kb], face[(kb + 1) % 4])
            links.setdefault(ea, []).append(eb)
            links.setdefault(eb, []).append(ea)
    tris: list[tuple[int, int, int]] = []
    left = set(links)
    while left:
        start = min(left)
        loop, prev, cur = [start], None, start
        while True:
            nxt = next(e for e in links[cur] if e != prev) if prev is not None else links[cur][0]
            if nxt == start:
                break
            loop.append(nxt)
            prev, cur = cur, nxt
        left -= set(loop)
        pts = [_mid(e) for e in loop]
        n = [0.0, 0.0, 0.0]
        for j in range(len(pts)):  # Newell normal of the loop
            p, q = pts[j], pts[(j + 1) % len(pts)]
            n[0] += (p[1] - q[1]) * (p[2] + q[2])
            n[1] += (p[2] - q[2]) * (p[0] + q[0])
            n[2] += (p[0] - q[0]) * (p[1] + q[1])
        c = tuple(sum(p[k] for p in pts) / len(pts) for k in range(3))
        g = _gradient(inside, c)  # points towards the inside
        if n[0] * g[0] + n[1] * g[1] + n[2] * g[2] > 0:
            loop.reverse()
        tris += [(loop[0], loop[j], loop[j + 1]) for j in range(1, len(loop) - 1)]
    return tris


@lru_cache(maxsize=1)
def table() -> torch.Tensor:
    """`[256, T, 3]` edge ids of each configuration's triangles, padded with -1."""
    cases = [_case(m) for m in range(256)]
    width = max(len(c) for c in cases)
    out = torch.full((256, width, 3), -1, dtype=torch.long)
    for m, tris in enumerate(cases):
        if tris:
            out[m, : len(tris)] = torch.tensor(tris)
    return out


def marching_cubes(values: torch.Tensor, level: float = 0.0, *, lo: float = -1.0, hi: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Vertices `[V, 3]` (float32, in [lo, hi]^3; axis k of `values` is coordinate k) and faces `[F, 3]` of the
    `level` surface of `values [D, D, D]`, faces wound counter-clockwise seen from outside (value < level)."""
    device = values.device
    d = values.shape[0]
    if values.shape != (d, d, d) or d < 2:
        raise ValueError(f"marching cubes takes a cubic grid of at least 2^3 values, got {tuple(values.shape)}")
    inside = values > level
    r = d - 1
    idx = torch.zeros((r, r, r), dtype=torch.int16, device=device)
    for i, (cx, cy, cz) in enumerate(CORNERS):
        idx |= inside[cx : cx + r, cy : cy + r, cz : cz + r].to(torch.int16) << i
    cells = torch.nonzero((idx > 0) & (idx < 255))
    if cells.numel() == 0:
        return torch.zeros(0, 3), torch.zeros(0, 3, dtype=torch.long)
    tab = table().to(device)
    tri = tab[idx[cells[:, 0], cells[:, 1], cells[:, 2]].long()]  # [C, T, 3]
    keep = tri[..., 0] >= 0
    cell_of = cells[:, None, None, :].expand(-1, tri.shape[1], 3, 3)[keep]  # [F, 3, 3]
    edges = tri[keep]  # [F, 3]
    e = torch.tensor(EDGES, device=device)  # [12, 3]: a, b, axis
    corner = torch.tensor(CORNERS, device=device)
    start = cell_of + corner[e[edges, 0]]  # [F, 3, 3] grid index of each edge's first corner
    axis = e[edges, 2]
    gid = ((start[..., 0] * d + start[..., 1]) * d + start[..., 2]) * 3 + axis
    uniq, inv = torch.unique(gid.reshape(-1), return_inverse=True)
    axis_u = uniq % 3
    lin = uniq // 3
    p0 = torch.stack([lin // (d * d), (lin // d) % d, lin % d], dim=-1)
    p1 = p0 + torch.nn.functional.one_hot(axis_u, 3)
    v0 = values[p0[:, 0], p0[:, 1], p0[:, 2]].float()
    v1 = values[p1[:, 0], p1[:, 1], p1[:, 2]].float()
    t = ((level - v0) / (v1 - v0)).clamp(0, 1).nan_to_num(0.5)
    pos = p0.float() + t[:, None] * (p1 - p0).float()
    verts = lo + pos * ((hi - lo) / r)
    faces = inv.view(-1, 3)
    good = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return verts.float(), faces[good]


def signed_volume(verts: torch.Tensor, faces: torch.Tensor) -> float:
    v = verts[faces].double()
    return float((v[:, 0] * torch.linalg.cross(v[:, 1], v[:, 2])).sum() / 6)
