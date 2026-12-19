"""Triangle-mesh clean-up in plain torch (CPU or CUDA tensors; every function follows the device of its inputs).

The steps of the TRELLIS.2 GLB export (o-voxel `postprocess.to_glb`, MIT, whose CUDA mesh library is replaced here):
drop degenerate and duplicate faces, take sheets apart at edges shared by more than two faces, make the winding consistent across
every manifold edge and point it outwards, fill small holes, and remove small floating parts. `vertices` are [V, 3]
float, `faces` [F, 3] long. Functions return new tensors; unused vertices are kept until `compact`.
"""

from __future__ import annotations

from typing import Callable

import torch

Check = Callable[[], None] | None


def add_at(total: torch.Tensor, index: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """`total.index_add_(0, index, values)` that adds in the same order every time. A card otherwise does not, and the last bits
    of a sum decide which edge collapses first: the same seed would give another mesh in every run."""
    if total.device.type == "cpu":
        return total.index_add_(0, index, values)
    before, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        return total.index_add_(0, index, values)
    finally:
        torch.use_deterministic_algorithms(before, warn_only=warn)


def face_areas(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    p = vertices[faces].double()
    return 0.5 * torch.linalg.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]).norm(dim=1)


def unique_edges(faces: torch.Tensor, n_vertices: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Undirected edges [E, 2] (low, high), the edge of every face corner [F, 3] (corner k: vertex k to k+1), and the
    number of faces on each edge [E]."""
    corners = torch.stack([faces, faces.roll(-1, dims=1)], dim=2).reshape(-1, 2)
    lo, hi = corners.min(dim=1).values, corners.max(dim=1).values
    keys, inverse, counts = torch.unique(lo * n_vertices + hi, return_inverse=True, return_counts=True)
    return torch.stack([keys // n_vertices, keys % n_vertices], dim=1), inverse.view(-1, 3), counts


def drop_degenerate(vertices: torch.Tensor, faces: torch.Tensor, min_area: float = 0.0) -> torch.Tensor:
    """Faces without a repeated vertex and with an area above `min_area`."""
    ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[ok]
    return faces[face_areas(vertices, faces) > min_area]


def drop_duplicates(faces: torch.Tensor) -> torch.Tensor:
    """The first of every set of faces on the same three vertices (either winding), in the original order."""
    if faces.shape[0] == 0:
        return faces
    _, inverse = torch.unique(faces.sort(dim=1).values, dim=0, return_inverse=True)
    first = torch.full((int(inverse.max()) + 1,), faces.shape[0], dtype=torch.long, device=faces.device)
    first.scatter_reduce_(0, inverse, torch.arange(faces.shape[0], device=faces.device), reduce="amin")
    return faces[first.sort().values]


def split_nonmanifold(vertices: torch.Tensor, faces: torch.Tensor, *attrs: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
    """Take apart what more than two faces share an edge of: the sheets that meet there each get their own copy of its
    vertices (as the release's mesh library does), so every face stays and no edge has more than two. Faces keep sharing a
    vertex when a fan of ordinary edges around it joins them. Returns (vertices, faces, *attrs) with the copies appended."""
    nv = vertices.shape[0]
    if faces.shape[0] == 0:
        return vertices, faces, *attrs
    _, corner_edge, counts = unique_edges(faces, nv)
    if int(counts.max()) <= 2:
        return vertices, faces, *attrs
    edge = corner_edge.reshape(-1)
    shared = torch.nonzero(counts[edge] == 2).squeeze(1)
    one, two = shared[torch.argsort(edge[shared], stable=True)].view(-1, 2).unbind(1)  # the half-edges of each ordinary edge
    after = lambda c: c - c % 3 + (c + 1) % 3  # noqa: E731  the next corner of the same face
    corner = faces.reshape(-1)
    same = corner[one] == corner[two]  # both faces run along the edge the same way
    ends = torch.cat([one, after(one)]), torch.cat([torch.where(same, two, after(two)), torch.where(same, after(two), two)])
    fan = connected(*ends, corner.numel())
    fans, slot = torch.unique(fan, return_inverse=True)
    owner = corner[fans]
    first = torch.full((nv,), fans.numel(), dtype=torch.long, device=faces.device)
    first.scatter_reduce_(0, owner, torch.arange(fans.numel(), device=faces.device), reduce="amin")
    copy = first[owner] != torch.arange(fans.numel(), device=faces.device)  # the first fan keeps the vertex
    index = torch.where(copy, nv + torch.cumsum(copy, 0) - 1, owner)
    return torch.cat([vertices, vertices[owner[copy]]]), index[slot].view(-1, 3), *(
        None if a is None else torch.cat([a, a[owner[copy]]]) for a in attrs)


def compact(vertices: torch.Tensor, faces: torch.Tensor, *attrs: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Drop unused vertices: (vertices, faces, *attrs) re-indexed."""
    used = torch.unique(faces.reshape(-1)) if faces.numel() else torch.zeros(0, dtype=torch.long, device=faces.device)
    remap = torch.full((vertices.shape[0],), -1, dtype=torch.long, device=faces.device)
    remap[used] = torch.arange(used.numel(), device=faces.device)
    return (vertices[used], remap[faces], *(a[used] for a in attrs))


def connected(src: torch.Tensor, dst: torch.Tensor, n: int) -> torch.Tensor:
    """Component label (the smallest member index) of each of `n` nodes joined by the edges `src`-`dst`: hooking to
    the smaller root plus pointer jumping, a few rounds for meshes."""
    parent = torch.arange(n, device=src.device)
    if src.numel() == 0:
        return parent
    while True:
        a, b = parent[src], parent[dst]
        if bool((a == b).all()):
            return parent
        low = torch.minimum(a, b)
        parent.scatter_reduce_(0, a, low, reduce="amin")
        parent.scatter_reduce_(0, b, low, reduce="amin")
        while True:
            jumped = parent[parent]
            if torch.equal(jumped, parent):
                break
            parent = jumped


def face_components(faces: torch.Tensor, n_vertices: int) -> torch.Tensor:
    """Component label of every face (faces sharing a vertex are in one component)."""
    if faces.shape[0] == 0:
        return torch.zeros(0, dtype=torch.long, device=faces.device)
    src = faces.reshape(-1)
    dst = faces.roll(-1, dims=1).reshape(-1)
    return connected(src, dst, n_vertices)[faces[:, 0]]


def remove_small_parts(vertices: torch.Tensor, faces: torch.Tensor, min_area: float) -> torch.Tensor:
    """Faces of the connected parts whose surface area is at least `min_area` (floaters below it go)."""
    if faces.shape[0] == 0 or min_area <= 0:
        return faces
    label = face_components(faces, vertices.shape[0])
    area = torch.zeros(vertices.shape[0], dtype=torch.float64, device=faces.device).index_add_(0, label, face_areas(vertices, faces))
    return faces[area[label] >= min_area]


def unify_orientation(vertices: torch.Tensor, faces: torch.Tensor, check: Check = None) -> torch.Tensor:
    """The faces with one winding across every manifold edge (two faces on an edge traverse it in opposite directions),
    each part turned so that its signed volume is positive (counter-clockwise seen from outside, as glTF expects).

    The flips spread breadth-first over the face adjacency from the lowest face of every part.
    """
    n = faces.shape[0]
    if n == 0:
        return faces
    device = faces.device
    _, corner_edge, counts = unique_edges(faces, vertices.shape[0])
    edge = corner_edge.reshape(-1)
    forward = (faces < faces.roll(-1, dims=1)).reshape(-1)
    shared = torch.nonzero(counts[edge] == 2).squeeze(1)
    shared = shared[torch.argsort(edge[shared], stable=True)].view(-1, 2)
    f1, f2 = shared[:, 0] // 3, shared[:, 1] // 3
    differ = forward[shared[:, 0]] == forward[shared[:, 1]]  # same direction: one of the two faces must turn
    src, dst, par = torch.cat([f1, f2]), torch.cat([f2, f1]), torch.cat([differ, differ]).to(torch.int8)
    part = connected(f1, f2, n)
    flip = torch.zeros(n, dtype=torch.int8, device=device)
    done = part == torch.arange(n, device=device)
    while True:
        step = done[src] & ~done[dst]
        if not bool(step.any()):
            break
        d = dst[step]
        flip.scatter_reduce_(0, d, flip[src[step]] ^ par[step], reduce="amax")
        done[d] = True
        if check is not None:
            check()
    out = torch.where(flip.bool()[:, None], faces[:, [0, 2, 1]], faces)
    p = vertices[out].double()
    p = p - p.reshape(-1, 3).mean(dim=0)
    vol = (p[:, 0] * torch.linalg.cross(p[:, 1], p[:, 2])).sum(dim=1)
    part_vol = torch.zeros(n, dtype=torch.float64, device=device).index_add_(0, part, vol)
    inward = part_vol[part] < 0
    return torch.where(inward[:, None], out[:, [0, 2, 1]], out)


def boundary_loops(vertices: torch.Tensor, faces: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The simple boundary loops of a consistently wound mesh: boundary half-edges a -> b [H, 2] (the hole lies on their
    other side), the loop label of each [H] and whether it is on a closed simple loop [H]. Loops through a vertex
    with more than one boundary edge in or out are left open."""
    nv = vertices.shape[0]
    device = faces.device
    a = faces.reshape(-1)
    b = faces.roll(-1, dims=1).reshape(-1)
    keys = a * nv + b
    sorted_keys = keys.sort().values
    rev = b * nv + a
    pos = torch.searchsorted(sorted_keys, rev).clamp_(max=max(keys.numel() - 1, 0))
    boundary = sorted_keys[pos] != rev
    ha, hb = a[boundary], b[boundary]
    out_deg = torch.bincount(ha, minlength=nv)
    in_deg = torch.bincount(hb, minlength=nv)
    good = (out_deg[ha] == 1) & (in_deg[ha] == 1) & (out_deg[hb] == 1) & (in_deg[hb] == 1)
    half = torch.stack([ha[good], hb[good]], dim=1)
    h = half.shape[0]
    if h == 0:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return half, empty, empty.bool()
    start = torch.full((nv,), -1, dtype=torch.long, device=device)
    start[half[:, 0]] = torch.arange(h, device=device)
    nxt = start[half[:, 1]]
    has = nxt >= 0
    jump = torch.where(has, nxt, torch.arange(h, device=device))
    label = torch.arange(h, device=device)
    for _ in range(max(1, (h - 1).bit_length()) + 1):
        label = torch.minimum(label, label[jump])
        jump = jump[jump]
    return half, label, has[jump]


def fill_holes(vertices: torch.Tensor, faces: torch.Tensor, max_perimeter: float, attrs: torch.Tensor | None = None
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Close every simple boundary loop whose perimeter is at most `max_perimeter` with a fan around a new vertex at its
    centroid (wound like the faces around it; per-vertex `attrs` [V, k] get the loop's mean there), unless the loop is the
    outline of a small loose sheet. Needs a
    consistently wound mesh (`unify_orientation`). Returns vertices, faces and attrs."""
    if faces.shape[0] == 0 or max_perimeter <= 0:
        return vertices, faces, attrs
    half, label, closed = boundary_loops(vertices, faces)
    if not bool(closed.any()):
        return vertices, faces, attrs
    h = half.shape[0]  # labels index all the half-edges, also those of loops left open
    half, label = half[closed], label[closed]
    seg = (vertices[half[:, 1]] - vertices[half[:, 0]]).double().norm(dim=1)
    perimeter = torch.zeros(h, dtype=torch.float64, device=faces.device).index_add_(0, label, seg)
    size = torch.bincount(label, minlength=h)
    keep = (perimeter[label] <= max_perimeter) & (size[label] >= 3)
    if not bool(keep.any()):
        return vertices, faces, attrs
    half, label = half[keep], label[keep]
    loops, slot = torch.unique(label, return_inverse=True)
    count = torch.bincount(slot, minlength=loops.numel())[:, None]

    def mean(t: torch.Tensor) -> torch.Tensor:
        s = add_at(torch.zeros(loops.numel(), t.shape[1], dtype=torch.float64, device=faces.device), slot, t[half[:, 0]].double())
        return (s / count).to(t.dtype)

    n = vertices.shape[0]
    vertices, attrs = torch.cat([vertices, mean(vertices)]), None if attrs is None else torch.cat([attrs, mean(attrs)])
    fan = torch.stack([half[:, 1], half[:, 0], n + slot], dim=1)
    # The rim of a scrap (a hair card, a lone triangle) is a loop as well; closing it would only give the scrap a back.
    part = connected(faces.reshape(-1), faces.roll(-1, dims=1).reshape(-1), vertices.shape[0])
    total = lambda f, at, size: torch.zeros(size, dtype=torch.float64, device=faces.device).index_add_(0, at, face_areas(vertices, f))  # noqa: E731
    part_area, cap_area = total(faces, part[faces[:, 0]], vertices.shape[0]), total(fan, slot, loops.numel())
    hole = part_area[part[half[:, 0]]] > 4 * cap_area[slot]
    return vertices, torch.cat([faces, fan[hole]]), attrs


def boundary_edge_count(faces: torch.Tensor, n_vertices: int) -> int:
    if faces.shape[0] == 0:
        return 0
    _, _, counts = unique_edges(faces, n_vertices)
    return int((counts == 1).sum())


def clean(vertices: torch.Tensor, faces: torch.Tensor, *attrs: torch.Tensor | None, min_area: float = 0.0) -> tuple[torch.Tensor | None, ...]:
    """Degenerate and duplicate faces removed, sheets that meet at an over-shared (non-manifold) edge taken apart, then floaters
    below `min_area` removed. Returns (vertices, faces, *attrs)."""
    faces = drop_degenerate(vertices, faces)
    faces = drop_duplicates(faces)
    vertices, faces, *attrs = split_nonmanifold(vertices, faces, *attrs)
    return vertices, remove_small_parts(vertices, faces, min_area), *attrs
