"""A triangle rasteriser in plain torch (the licence-clean stand-in for nvdiffrast's rasterize/interpolate).

Each triangle is expanded to the pixel centres of its screen bounding box, tested with edge functions, and the nearest
fragment per pixel wins through one ``scatter_reduce("amin")`` on a (depth, triangle) key. Work is chunked so the
number of (triangle, pixel) pairs held at once stays bounded.
"""

from __future__ import annotations

import torch

_EMPTY = torch.iinfo(torch.int64).max
_DEPTH_STEPS = (1 << 31) - 1


def _screen(pos_clip: torch.Tensor, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    w = pos_clip[:, 3:4]
    ndc = pos_clip[:, :3] / torch.where(w.abs() < 1e-12, torch.full_like(w, 1e-12), w)
    x = (ndc[:, 0] + 1.0) * 0.5 * width
    y = (1.0 - ndc[:, 1]) * 0.5 * height
    return torch.stack([x, y, ndc[:, 2]], dim=-1), pos_clip[:, 3]


def _edge(ax, ay, bx, by, px, py):
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def rasterize(
    pos_clip: torch.Tensor,
    faces: torch.Tensor,
    height: int,
    width: int,
    *,
    max_pairs: int = 1 << 22,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rasterise triangles given in homogeneous clip space.

    Args:
        pos_clip: [V, 4] clip-space positions (``proj @ view @ [x, y, z, 1]``).
        faces: [F, 3] vertex indices. Both windings are drawn (no culling).
        height, width: output size in pixels.
        max_pairs: upper bound on (triangle, pixel) candidate pairs per chunk; lower it to save memory.

    Returns:
        tri_id [H, W] long, -1 where no triangle covers the pixel centre;
        bary [H, W, 3] perspective-correct barycentrics of the covering triangle (zeros where empty);
        depth [H, W] NDC depth in [-1, 1] (+inf where empty).

    Triangles with a vertex at or behind the camera plane (clip w <= 0) are skipped rather than clipped; fragments
    outside the near/far range are dropped.
    """
    device = pos_clip.device
    pos_clip = pos_clip.float()
    faces = faces.long()
    scr, wclip = _screen(pos_clip, height, width)
    tri = scr[faces]  # [F, 3, 3]
    x0, y0 = tri[:, 0, 0], tri[:, 0, 1]
    x1, y1 = tri[:, 1, 0], tri[:, 1, 1]
    x2, y2 = tri[:, 2, 0], tri[:, 2, 1]
    area = _edge(x0, y0, x1, y1, x2, y2)

    jmin = torch.ceil(torch.minimum(torch.minimum(x0, x1), x2) - 0.5).clamp(min=0)
    jmax = torch.floor(torch.maximum(torch.maximum(x0, x1), x2) - 0.5).clamp(max=width - 1)
    imin = torch.ceil(torch.minimum(torch.minimum(y0, y1), y2) - 0.5).clamp(min=0)
    imax = torch.floor(torch.maximum(torch.maximum(y0, y1), y2) - 0.5).clamp(max=height - 1)
    keep = (
        (wclip[faces] > 1e-8).all(dim=1)
        & (area.abs() > 1e-12)
        & (jmax >= jmin)
        & (imax >= imin)
        & torch.isfinite(tri).flatten(1).all(dim=1)
    )
    fids = torch.nonzero(keep).squeeze(1)

    buf = torch.full((height * width,), _EMPTY, dtype=torch.int64, device=device)
    if fids.numel():
        bw = (jmax[fids] - jmin[fids] + 1).long()
        bh = (imax[fids] - imin[fids] + 1).long()
        counts = bw * bh
        ends = torch.cumsum(counts, 0)
        start = 0
        n = fids.numel()
        while start < n:
            base = int(ends[start - 1]) if start else 0
            stop = int(torch.searchsorted(ends, base + max_pairs, right=True))
            stop = max(stop, start + 1)
            _raster_chunk(buf, fids[start:stop], counts[start:stop], bw[start:stop], jmin, imin, tri, area, width)
            start = stop

    tri_id = torch.full((height * width,), -1, dtype=torch.int64, device=device)
    hit = buf != _EMPTY
    tri_id[hit] = buf[hit] & 0xFFFFFFFF
    bary = torch.zeros(height * width, 3, device=device)
    depth = torch.full((height * width,), float("inf"), device=device)
    if hit.any():
        pix = torch.nonzero(hit).squeeze(1)
        t = tri_id[pix]
        px = (pix % width).float() + 0.5
        py = torch.div(pix, width, rounding_mode="floor").float() + 0.5
        b = _bary(tri[t], area[t], px, py)
        depth[pix] = (b * tri[t][:, :, 2]).sum(-1)
        persp = b / wclip[faces[t]]
        bary[pix] = persp / persp.sum(-1, keepdim=True)
    return tri_id.view(height, width), bary.view(height, width, 3), depth.view(height, width)


def _bary(tri: torch.Tensor, area: torch.Tensor, px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
    x0, y0 = tri[:, 0, 0], tri[:, 0, 1]
    x1, y1 = tri[:, 1, 0], tri[:, 1, 1]
    x2, y2 = tri[:, 2, 0], tri[:, 2, 1]
    b0 = _edge(x1, y1, x2, y2, px, py) / area
    b1 = _edge(x2, y2, x0, y0, px, py) / area
    return torch.stack([b0, b1, 1.0 - b0 - b1], dim=-1)


def _raster_chunk(buf, fids, counts, bw, jmin, imin, tri, area, width):
    device = buf.device
    total = int(counts.sum())
    local = torch.repeat_interleave(torch.arange(fids.numel(), device=device), counts)
    offset = torch.arange(total, device=device) - (torch.cumsum(counts, 0) - counts)[local]
    f = fids[local]
    w = bw[local]
    j = jmin[f].long() + offset % w
    i = imin[f].long() + torch.div(offset, w, rounding_mode="floor")
    b = _bary(tri[f], area[f], j.float() + 0.5, i.float() + 0.5)
    z = (b * tri[f][:, :, 2]).sum(-1)
    inside = (b >= -1e-6).all(dim=1) & (z >= -1.0) & (z <= 1.0)
    if not inside.any():
        return
    f, i, j, z = f[inside], i[inside], j[inside], z[inside]
    q = (((z + 1.0) * 0.5).clamp(0.0, 1.0) * _DEPTH_STEPS).long()
    key = (q << 32) | f
    buf.scatter_reduce_(0, i * width + j, key, reduce="amin")


def interpolate(attr: torch.Tensor, faces: torch.Tensor, tri_id: torch.Tensor, bary: torch.Tensor) -> torch.Tensor:
    """Interpolate a per-vertex attribute over rasterised pixels.

    ``attr`` is [V, C] indexed by ``faces`` [F, 3] (pass ``uvs, uv_faces`` for UVs on their own index buffer).
    Returns [..., C] with the leading shape of ``tri_id``; empty pixels are zero.
    """
    flat = tri_id.reshape(-1)
    out = torch.zeros(flat.numel(), attr.shape[-1], dtype=attr.dtype, device=attr.device)
    hit = flat >= 0
    if hit.any():
        corners = attr[faces.long()[flat[hit]]]  # [N, 3, C]
        out[hit] = (bary.reshape(-1, 3)[hit].unsqueeze(-1).to(attr.dtype) * corners).sum(1)
    return out.view(*tri_id.shape, attr.shape[-1])
