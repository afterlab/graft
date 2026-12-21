"""Hole filling after the sparse marching cubes (the release's `direct3d/utils/fill_holes.py` and its CUDA ear clipper
`third_party/fill_holes/src/fillhole.cpp`, `fillhole_kernel.cu`, MIT; see SOURCE.md), in torch and numpy.

First the faces with two open edges and the first face on each edge shared by more than two faces are dropped. The open
edges of the faces left (but not of a face whose three edges are open) are reversed and chained into loops the release's
way (from the lowest vertex; at a vertex with two ways on, the way is chosen by how many loops used it). Every loop whose
edges are all at most `max_edge` long is ear-clipped: each step cuts off the corner with the smallest interior angle
(seen against the loop's normal) whose new edge is also short enough, an edge the mesh already has counting 10 more; a
loop is kept only when it was clipped to the end.
"""

from __future__ import annotations

import math

import numpy as np
import torch


def _group(faces: torch.Tensor, nv: int):
    edges = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    keys = edges.amin(dim=1).long() * nv + edges.amax(dim=1).long()
    unique, inverse, counts = torch.unique(keys, return_inverse=True, return_counts=True)
    first = torch.full_like(unique, edges.shape[0])
    first.scatter_reduce_(0, inverse, torch.arange(edges.shape[0], device=faces.device), reduce="amin")
    return edges, unique, counts, first


def boundary_loops(boundary: np.ndarray) -> list[list[int]]:
    """The release's loop builder over directed edges `[K, 2]` (in their order)."""
    ways: dict[int, list[int]] = {}
    for a, b in boundary.tolist():
        ways.setdefault(a, []).append(b)
    used: dict[int, int] = {}
    visited: set[int] = set()
    loops = []
    for start in sorted(ways):
        if start in visited:
            continue
        loop, seen = [start], {start}
        visited.add(start)
        cur, prev, nxt = start, -1, -1
        while True:
            options = ways.get(cur, [])
            if not options:
                break
            nxt = options[0] if len(options) == 1 or prev == -1 else options[used.get(cur, 0) % 2]
            if nxt in seen:
                break
            loop.append(nxt)
            seen.add(nxt)
            prev, cur = cur, nxt
        if nxt != loop[0]:
            used[nxt] = used.get(nxt, 0) + 1
            continue
        if len(loop) >= 3:
            for v in loop:
                used[v] = used.get(v, 0) + 1
                visited.add(v)
            loops.append(loop)
    return loops


def clip_loop(loop: list[int], vertices: np.ndarray, edge_keys: np.ndarray, max_edge: float) -> np.ndarray | None:
    """Triangles `[len - 2, 3]` of one loop, or None when it is not filled."""
    ring = np.asarray(loop, dtype=np.int64)
    p = vertices[ring]
    limit = max_edge * max_edge
    if math.isfinite(max_edge) and (((p - np.roll(p, -1, axis=0)).astype(np.float64) ** 2).sum(axis=1) > limit).any():
        return None
    if ring.shape[0] == 3:  # every corner gives the same triangle
        return np.asarray([[loop[2], loop[0], loop[1]]], dtype=np.int64)
    normal = np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0, dtype=np.float32)
    normal = normal / (np.float32(np.sqrt((normal * normal).sum())) + np.float32(1e-12))
    tris = []
    while ring.shape[0] > 2:
        prev, nxt = np.roll(ring, 1), np.roll(ring, -1)
        a, b, c = vertices[prev], vertices[ring], vertices[nxt]
        v1, v2 = b - a, c - b
        l1 = np.sqrt((v1 * v1).sum(axis=1)) + np.float32(1e-8)
        l2 = np.sqrt((v2 * v2).sum(axis=1)) + np.float32(1e-8)
        cos = np.clip(-(v1 * v2).sum(axis=1) / (l1 * l2), -1, 1).astype(np.float32)
        theta = np.arccos(cos)
        theta = np.where((np.cross(v1, v2) * normal).sum(axis=1) < 0, np.float32(2 * math.pi) - theta, theta).astype(np.float32)
        key = np.minimum(prev, nxt) << 32 | np.maximum(prev, nxt)
        pos = np.searchsorted(edge_keys, key).clip(max=edge_keys.shape[0] - 1)
        theta = theta + np.where(edge_keys[pos] == key, np.float32(10), np.float32(0))
        if math.isfinite(max_edge):
            theta = np.where((((c - a).astype(np.float64)) ** 2).sum(axis=1) <= limit, theta, np.inf)
        best = int(np.argmin(theta))
        if not np.isfinite(theta[best]):
            return None
        tris.append((int(prev[best]), int(ring[best]), int(nxt[best])))
        ring = np.delete(ring, best)
    return np.asarray(tris, dtype=np.int64).reshape(-1, 3)


def fill_holes(vertices: torch.Tensor, faces: torch.Tensor, max_edge: float = 0.30) -> torch.Tensor:
    """The faces with the release's clean-up and hole filling (vertices unchanged)."""
    if faces.shape[0] == 0:
        return faces
    nv = vertices.shape[0]
    edges, unique, counts, first = _group(faces, nv)
    nf = faces.shape[0]
    ids, number = torch.unique(first[counts == 1] % nf, return_counts=True)
    keep = torch.ones(nf, dtype=torch.bool, device=faces.device)
    keep[ids[number == 2]] = False
    keep[first[counts > 2] % nf] = False
    if not bool(keep.all()):
        faces = faces[keep]
        if faces.shape[0] == 0:
            return faces
        edges, unique, counts, first = _group(faces, nv)
        nf = faces.shape[0]
    boundary = first[counts == 1]
    if boundary.numel() == 0:
        return faces
    _, inverse, per_face = torch.unique(boundary % nf, return_inverse=True, return_counts=True)
    directed = edges[boundary[per_face[inverse] < 3]][:, [1, 0]]
    if directed.shape[0] == 0:
        return faces
    edge_keys = np.sort((unique // nv).cpu().numpy() << 32 | (unique % nv).cpu().numpy())
    points = vertices.detach().float().cpu().numpy()
    filled = [t for loop in boundary_loops(directed.cpu().numpy()) if (t := clip_loop(loop, points, edge_keys, max_edge)) is not None]
    if not filled:
        return faces
    return torch.cat([faces, torch.from_numpy(np.concatenate(filled)).to(faces.device, faces.dtype)])
