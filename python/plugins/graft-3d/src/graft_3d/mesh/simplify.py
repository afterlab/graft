"""Quadric-error mesh simplification in plain torch (the licence-clean stand-in for the CUDA mesh library of the
TRELLIS.2 GLB export).

Garland-Heckbert quadrics (area-weighted face planes, summed per vertex and carried through collapses), collapsed in
parallel rounds: every round ranks the edges by their quadric cost, takes the cheapest ones that are each the cheapest
edge touching all faces around both ends (so no two collapses of a round share a face), and drops a collapse that
would break the link condition (non-manifold result) or turn a surviving face over; a dropped edge steps aside so the
next cheapest around it gets its turn. Open borders shrink along themselves, held in place by extra quadrics across
them; edges of more than two faces keep their vertices. Works on CPU and CUDA tensors.
"""

from __future__ import annotations

from typing import Callable

import torch

from graft_3d.mesh.clean import unique_edges

_BIG = torch.iinfo(torch.int64).max
CHUNK = 1 << 20  # faces or edges worked out at once: their 4x4 matrices would fill the card on a surface of ten million
BORDER = 10.0  # weight of the planes that hold an open border in place, against the area weight of the faces


def quadrics(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """[V, 4, 4] float64: the sum over each vertex's faces of area * plane plane^T."""
    q = torch.zeros(vertices.shape[0], 4, 4, dtype=torch.float64, device=vertices.device)
    for part in faces.split(CHUNK):
        p = vertices[part].double()
        n = torch.linalg.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        twice = n.norm(dim=1, keepdim=True)
        unit = n / twice.clamp(min=1e-300)
        plane = torch.cat([unit, -(unit * p[:, 0]).sum(dim=1, keepdim=True)], dim=1)
        k = (0.5 * twice)[:, :, None] * plane[:, :, None] * plane[:, None, :]
        for i in range(3):
            q.index_add_(0, part[:, i], k)
    return q


def border_quadrics(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """[V, 4, 4] float64: for every open edge, the plane through it across its face, added to both ends."""
    q = torch.zeros(vertices.shape[0], 4, 4, dtype=torch.float64, device=vertices.device)
    _, corner_edge, counts = unique_edges(faces, vertices.shape[0])
    half = torch.nonzero(counts[corner_edge.reshape(-1)] == 1).squeeze(1)
    if half.numel() == 0:
        return q
    face = faces[half // 3]
    a, b = faces.reshape(-1)[half], faces.roll(-1, dims=1).reshape(-1)[half]
    p = vertices[face].double()
    along = vertices[b].double() - vertices[a].double()
    n = torch.linalg.cross(along, torch.linalg.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
    unit = n / n.norm(dim=1, keepdim=True).clamp(min=1e-300)
    plane = torch.cat([unit, -(unit * vertices[a].double()).sum(dim=1, keepdim=True)], dim=1)
    k = BORDER * (along * along).sum(dim=1)[:, None, None] * plane[:, :, None] * plane[:, None, :]
    return q.index_add_(0, a, k).index_add_(0, b, k)


def _cost(q: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    h = torch.cat([x, torch.ones_like(x[:, :1])], dim=1)
    return torch.einsum("ei,eij,ej->e", h, q, h).clamp(min=0)


def _placement(q: torch.Tensor, pu: torch.Tensor, pv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Best position and cost for each edge: the quadric minimum (slightly pulled to the midpoint so flat regions stay
    solvable, and only within an edge length of it), else the better of the ends and the midpoint."""
    mid = 0.5 * (pu + pv)
    a, b = q[:, :3, :3], q[:, :3, 3]
    lam = 1e-6 * a.diagonal(dim1=1, dim2=2).sum(dim=1).clamp(min=1e-300)
    eye = torch.eye(3, dtype=q.dtype, device=q.device)
    opt = torch.linalg.solve(a + lam[:, None, None] * eye, (-b + lam[:, None] * mid).unsqueeze(-1)).squeeze(-1)
    length = (pv - pu).norm(dim=1)
    near = torch.isfinite(opt).all(dim=1) & ((opt - mid).norm(dim=1) <= length)
    opt = torch.where(near[:, None], opt, mid)
    cands = torch.stack([opt, mid, pu, pv])  # [4, E, 3]
    costs = torch.stack([_cost(q, c) for c in cands])
    best = costs.argmin(dim=0)
    pick = torch.arange(best.numel(), device=q.device)
    return cands[best, pick], costs[best, pick]


def _common_neighbours(edges: torch.Tensor, u: torch.Tensor, w: torch.Tensor, nv: int) -> torch.Tensor:
    """Number of vertices adjacent to both ends of each (u, w)."""
    src = torch.cat([edges[:, 0], edges[:, 1]])
    dst = torch.cat([edges[:, 1], edges[:, 0]])
    order = torch.argsort(src)
    src, dst = src[order], dst[order]
    rowptr = torch.searchsorted(src, torch.arange(nv + 1, device=src.device))
    out = torch.zeros(u.numel(), dtype=torch.long, device=u.device)
    if u.numel() == 0:
        return out
    which, nbr = [], []
    for ends in (u, w):
        deg = rowptr[ends + 1] - rowptr[ends]
        owner = torch.repeat_interleave(torch.arange(ends.numel(), device=u.device), deg)
        offs = torch.arange(int(deg.sum()), device=u.device) - torch.repeat_interleave(torch.cumsum(deg, 0) - deg, deg)
        which.append(owner)
        nbr.append(dst[rowptr[ends][owner] + offs])
    key = torch.cat(which) * nv + torch.cat(nbr)
    keys, counts = torch.unique(key, return_counts=True)
    twice = keys[counts == 2] // nv
    return out.index_add_(0, twice, torch.ones_like(twice))


def simplify(vertices: torch.Tensor, faces: torch.Tensor, target: int, *, attrs: torch.Tensor | None = None, pool: float = 0.5,
             min_cos: float = 0.2, max_rounds: int = 1000, check: Callable[[int, int], None] | None = None
             ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Collapse edges until at most `target` faces remain (or nothing more can collapse).

    `attrs` [V, k] (vertex colours, ...) are interpolated along each collapsed edge. `pool` is the share of the
    cheapest edges a round considers; `min_cos` the smallest cosine between a surviving face's normal before and after a
    collapse. `check(faces_now, round)` is called once per round (progress, cancellation). Unused vertices are kept
    (see `clean.compact`). Returns vertices, faces and attrs.
    """
    v = vertices.detach().clone().double()
    f = faces.detach().long().clone()
    a = None if attrs is None else attrs.detach().clone().double()
    nv = v.shape[0]
    q = quadrics(v, f) + border_quadrics(v, f)
    aside = torch.zeros(0, dtype=torch.long, device=f.device)  # edges that could not collapse since the last restart
    gained = False  # whether anything collapsed since then
    for rnd in range(max_rounds):
        nf = f.shape[0]
        if check is not None:
            check(nf, rnd)
        if nf <= target:
            break
        edges, _, counts = unique_edges(f, nv)
        locked = torch.zeros(nv, dtype=torch.bool, device=f.device)
        locked[edges[counts > 2].reshape(-1)] = True
        open_edge = counts == 1
        border = torch.bincount(edges[open_edge].reshape(-1), minlength=nv)
        locked |= border > 2  # borders that touch here
        on = border > 0
        # An inner edge between two border vertices would pinch the surface there.
        ok = ~locked[edges[:, 0]] & ~locked[edges[:, 1]] & (open_edge | ~(on[edges[:, 0]] & on[edges[:, 1]]))
        keys = edges[:, 0] * nv + edges[:, 1]
        if aside.numel():
            ok &= ~torch.isin(keys, aside)
        free = torch.nonzero(ok).squeeze(1)
        if free.numel() == 0:
            if not gained:
                break
            aside, gained = aside[:0], False
            continue
        u, w, gone, keys = edges[free, 0], edges[free, 1], counts[free], keys[free]
        parts = [_placement(q[cu] + q[cw], v[cu], v[cw]) for cu, cw in zip(u.split(CHUNK), w.split(CHUNK))]
        x, cost = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
        del parts
        inner = gone == 2  # an inner edge that ends on the border collapses onto it
        x = torch.where((inner & on[u])[:, None], v[u], torch.where((inner & on[w])[:, None], v[w], x))
        k = max(1, min(free.numel(), int(pool * free.numel())))
        order = torch.argsort(cost, stable=True)[:k]
        u, w, x, gone, keys = u[order], w[order], x[order], gone[order], keys[order]
        rank = torch.arange(k, device=f.device)
        vmin = torch.full((nv,), _BIG, dtype=torch.long, device=f.device)
        vmin.scatter_reduce_(0, u, rank, reduce="amin")
        vmin.scatter_reduce_(0, w, rank, reduce="amin")
        fmin = vmin[f].min(dim=1).values
        vfm = torch.full((nv,), _BIG, dtype=torch.long, device=f.device)
        vfm.scatter_reduce_(0, f.reshape(-1), fmin.repeat_interleave(3), reduce="amin")
        ok = torch.minimum(vfm[u], vfm[w]) == rank
        u, w, x, rank, gone, keys = u[ok], w[ok], x[ok], rank[ok], gone[ok], keys[ok]
        # link condition: an edge's ends share exactly the vertices opposite it (two, or one on a border)
        link = _common_neighbours(edges, u, w, nv) == gone
        refused = [keys[~link]]
        u, w, x, rank, gone, keys = u[link], w[link], x[link], rank[link], gone[link], keys[link]
        # no surviving face turns over
        slot = torch.full((nv,), -1, dtype=torch.long, device=f.device)
        ids = torch.arange(u.numel(), device=f.device)
        slot[u], slot[w] = ids, ids
        fs = slot[f]
        moving = fs >= 0
        survive = moving.any(dim=1) & (moving.sum(dim=1) == 1)
        if bool(survive.any()):
            sf, ss = f[survive], fs[survive]
            old = v[sf]
            new = torch.where((ss >= 0)[:, :, None], x[ss.clamp(min=0)], old)
            n_old = torch.linalg.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
            n_new = torch.linalg.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0])
            dot = (n_old * n_new).sum(dim=1)
            bad = dot <= min_cos * n_old.norm(dim=1) * n_new.norm(dim=1)
            reject = torch.zeros(u.numel(), dtype=torch.bool, device=f.device)
            reject[ss.max(dim=1).values[bad]] = True
            keep = ~reject
            refused.append(keys[reject])
            u, w, x, rank, gone = u[keep], w[keep], x[keep], rank[keep], gone[keep]
        aside = torch.cat([aside, *refused])
        first = torch.argsort(rank)
        first = first[torch.cumsum(gone[first], 0) - gone[first] < nf - target]
        u, w, x = u[first], w[first], x[first]
        if u.numel() == 0:
            continue
        gained = True
        if a is not None:
            pu, pw = v[u], v[w]
            d = pw - pu
            t = ((x - pu) * d).sum(dim=1) / (d * d).sum(dim=1).clamp(min=1e-300)
            t = t.clamp(0, 1)[:, None]
            a[u] = (1 - t) * a[u] + t * a[w]
        v[u] = x
        q[u] += q[w]
        remap = torch.arange(nv, device=f.device)
        remap[w] = u
        f = remap[f]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    return v.to(vertices.dtype), f, None if a is None else a.to(attrs.dtype)
