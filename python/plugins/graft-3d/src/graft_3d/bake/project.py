"""Texture space: UV position/normal maps, back-projection of view images into a texture, seam padding and hole fill."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from graft_3d.mesh.clean import add_at

from .camera import Camera
from .raster import interpolate, rasterize
from .render import vertex_normals


@dataclass
class UVMaps:
    """Texture-space maps of a mesh: which texels a triangle covers and the surface point and normal there."""

    mask: torch.Tensor  # [S, S] bool
    tri_id: torch.Tensor  # [S, S] long
    position: torch.Tensor  # [S, S, 3] world space
    normal: torch.Tensor  # [S, S, 3] world space, unit length


def uv_maps(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    uvs: torch.Tensor,
    uv_faces: torch.Tensor | None = None,
    size: int = 1024,
    *,
    normals: torch.Tensor | None = None,
    max_pairs: int = 1 << 22,
) -> UVMaps:
    """Rasterise the mesh in UV space at ``size`` x ``size`` texels (position map, normal map, coverage mask)."""
    faces = faces.long()
    uv_faces = faces if uv_faces is None else uv_faces.long()
    vertices = vertices.float()
    if normals is None:
        normals = vertex_normals(vertices, faces)
    uv = uvs.float()
    clip = torch.cat([uv * 2.0 - 1.0, torch.zeros_like(uv[:, :1]), torch.ones_like(uv[:, :1])], dim=1)
    tri_id, bary, _ = rasterize(clip, uv_faces, size, size, max_pairs=max_pairs)
    _thin_faces(uv, uv_faces, tri_id, bary)
    position = interpolate(vertices, faces, tri_id, bary)
    normal = F.normalize(interpolate(normals.float(), faces, tri_id, bary), dim=-1, eps=1e-12)
    return UVMaps(tri_id >= 0, tri_id, position, normal)


def _thin_faces(uv: torch.Tensor, uv_faces: torch.Tensor, tri_id: torch.Tensor, bary: torch.Tensor) -> None:
    """Give faces that cover no texel centre the texel under their own centre, when no other face has it (in place)."""
    size, count = tri_id.shape[0], uv_faces.shape[0]
    hit = torch.zeros(count, dtype=torch.bool, device=uv.device)
    hit[tri_id[tri_id >= 0]] = True
    lost = torch.nonzero(~hit).squeeze(1)
    if lost.numel() == 0:
        return
    center = uv[uv_faces[lost]].mean(1)
    col = (center[:, 0] * size).floor().long().clamp(0, size - 1)
    row = ((1.0 - center[:, 1]) * size).floor().long().clamp(0, size - 1)
    first = torch.full((size * size,), count, device=uv.device).scatter_reduce_(0, row * size + col, lost, "amin").view(size, size)
    free = (tri_id < 0) & (first < count)
    tri_id[free] = first[free].to(tri_id.dtype)
    bary[free] = 1.0 / 3.0


def back_project(
    images: torch.Tensor,
    cameras: list[Camera],
    vertices: torch.Tensor,
    faces: torch.Tensor,
    maps: UVMaps,
    *,
    view_weights: list[float] | None = None,
    alpha: torch.Tensor | None = None,
    cos_power: float = 4.0,
    min_cos: float = 0.05,
    depth_tol: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bake view images back into a texture.

    Each covered texel is projected into every view; it takes a view's colour when it is the visible surface there
    (its depth matches the view's depth buffer within ``depth_tol``, default 0.5 % of the mesh's bounding-box
    diagonal) and faces the camera. Views are blended with weight ``cos(normal, to-camera) ** cos_power`` times
    ``view_weights``; ``alpha`` [N, H, W] (e.g. a generated image's foreground mask) scales the weight per pixel.

    Args:
        images: [N, H, W, C] one image per camera.
        maps: the mesh's ``uv_maps`` at the output texture size.

    Returns:
        texture [S, S, C] (zeros where no view saw the texel) and weight [S, S] (the summed blend weight; > 0 = seen).
    """
    n_views, height, width, channels = images.shape
    device = images.device
    faces = faces.long()
    vertices = vertices.float().to(device)
    if depth_tol is None:
        depth_tol = 0.005 * float((vertices.max(0).values - vertices.min(0).values).norm())
    texels = torch.nonzero(maps.mask.reshape(-1)).squeeze(1)
    pos = maps.position.reshape(-1, 3)[texels].to(device)
    nrm = maps.normal.reshape(-1, 3)[texels].to(device)
    acc = torch.zeros(texels.numel(), channels, device=device)
    wsum = torch.zeros(texels.numel(), device=device)
    for k, cam in enumerate(cameras):
        cam = cam.to(device)
        tri_id, bary, _ = rasterize(cam.clip(vertices), faces, height, width)
        vis_depth = interpolate(cam.view_depth(vertices).unsqueeze(1), faces, tri_id, bary)[..., 0]
        vis_depth = torch.where(tri_id >= 0, vis_depth, torch.full_like(vis_depth, float("inf")))

        clip = cam.clip(pos)
        ndc = clip[:, :2] / clip[:, 3:4]
        to_cam = -cam.forward.expand_as(pos) if cam.is_ortho else F.normalize(cam.eye - pos, dim=-1)
        cos = (nrm * to_cam).sum(-1)
        jx = ((ndc[:, 0] + 1.0) * 0.5 * width).floor().long()
        iy = ((1.0 - ndc[:, 1]) * 0.5 * height).floor().long()
        inside = (clip[:, 3] > 0) & (jx >= 0) & (jx < width) & (iy >= 0) & (iy < height)
        jx, iy = jx.clamp(0, width - 1), iy.clamp(0, height - 1)
        visible = inside & (cos > min_cos) & (cam.view_depth(pos) <= vis_depth[iy, jx] + depth_tol)
        weight = cos.clamp(min=0.0) ** cos_power * visible
        if view_weights is not None:
            weight = weight * float(view_weights[k])
        if alpha is not None:
            weight = weight * alpha[k].to(device)[iy, jx]
        grid = torch.stack([ndc[:, 0], -ndc[:, 1]], dim=-1).view(1, 1, -1, 2).to(images.dtype)
        img = images[k].permute(2, 0, 1).unsqueeze(0)
        color = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0].T
        acc += weight.unsqueeze(1) * color.float()
        wsum += weight
    size = maps.mask.shape
    texture = torch.zeros(size[0] * size[1], channels, device=device)
    weight_map = torch.zeros(size[0] * size[1], device=device)
    seen = wsum > 0
    texture[texels[seen]] = acc[seen] / wsum[seen].unsqueeze(1)
    weight_map[texels] = wsum
    return texture.view(*size, channels), weight_map.view(*size)


def fill_surface(texture: torch.Tensor, seen: torch.Tensor, maps: UVMaps, *, cells: int = 128) -> torch.Tensor:
    """Colour the covered texels no view saw from the seen surface around them in space.

    Neighbours in the atlas belong to unrelated charts, so a hole is not filled from there: the seen colours are averaged on
    grids of ``cells``^3, (cells/2)^3, ... over the mesh's bounds and a texel takes the finest one that has any near it.
    """
    covered = torch.nonzero(maps.mask.reshape(-1)).squeeze(1)
    known = seen.reshape(-1)[covered]
    if covered.numel() == 0 or not known.any() or known.all():
        return texture
    channels = texture.shape[-1]
    flat = texture.reshape(-1, channels)
    pos = maps.position.reshape(-1, 3)[covered]
    lo, hi = pos.amin(0), pos.amax(0)
    pos = (pos - lo) / (hi - lo).max().clamp(min=1e-12)
    have, colors = pos[known], flat[covered[known]].float()
    rest, out = covered[~known], flat.clone()
    want = pos[~known]
    while rest.numel():
        at = (have * cells).long().clamp(0, cells - 1)
        cell = (at[:, 2] * cells + at[:, 1]) * cells + at[:, 0]
        total = add_at(torch.zeros(cells**3, channels + 1, device=texture.device), cell, torch.cat([colors, torch.ones_like(colors[:, :1])], dim=1))
        grid = total.T.reshape(1, channels + 1, cells, cells, cells)
        got = F.grid_sample(grid, (want * 2.0 - 1.0).view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0, 0].T
        near = got[:, -1] > 1e-3
        out[rest[near]] = (got[near, :-1] / got[near, -1:]).to(out.dtype)
        rest, want = rest[~near], want[~near]
        if cells == 1:
            break
        cells = max(1, cells // 2)
    return out.view_as(texture)


def pad_seams(texture: torch.Tensor, mask: torch.Tensor, pixels: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Grow the valid texels of an [S, S, C] texture outward by ``pixels`` rings (mean of valid 3x3 neighbours).

    This is the gutter that keeps bilinear filtering and mipmaps from bleeding background colour across UV seams.
    Returns the padded texture and the grown mask.
    """
    img = (texture * mask.unsqueeze(-1)).permute(2, 0, 1).unsqueeze(0).float()
    m = mask.float().view(1, 1, *mask.shape)
    kernel = torch.ones(1, 1, 3, 3, device=texture.device)
    for _ in range(pixels):
        num = F.conv2d(img, kernel.expand(img.shape[1], 1, 3, 3), padding=1, groups=img.shape[1])
        den = F.conv2d(m, kernel, padding=1)
        grow = (den > 0) & (m == 0)
        if not grow.any():
            break
        img = torch.where(grow, num / den.clamp(min=1.0), img)
        m = torch.where(grow, torch.ones_like(m), m)
    return img[0].permute(1, 2, 0).to(texture.dtype), m[0, 0] > 0


def fill_holes(texture: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Fill every invalid texel of an [S, S, C] texture by push-pull (mask-weighted pyramid, coarse to fine).

    For the space between charts; texels no view saw take their colour from the surface around them (``fill_surface``).
    """
    img = (texture * mask.unsqueeze(-1)).permute(2, 0, 1).unsqueeze(0).float()
    m = mask.float().view(1, 1, *mask.shape)
    if m.sum() == 0:
        return texture
    levels = [(img, m)]
    while min(levels[-1][0].shape[-2:]) > 1 and bool((levels[-1][1] == 0).any()):
        i, w = levels[-1]
        h2, w2 = (i.shape[-2] + 1) // 2, (i.shape[-1] + 1) // 2
        s = F.interpolate(i, size=(h2, w2), mode="area")
        ws = F.interpolate(w, size=(h2, w2), mode="area")
        levels.append((s / ws.clamp(min=1e-8) * (ws > 0), (ws > 0).float()))
    filled, _ = levels[-1]
    for i, w in reversed(levels[:-1]):
        up = F.interpolate(filled, size=i.shape[-2:], mode="bilinear", align_corners=False)
        # Coarser levels hold mean colours, finer levels hold the same normalised colours where valid.
        filled = torch.where(w > 0, i / torch.where(w > 0, w, torch.ones_like(w)), up)
    return filled[0].permute(1, 2, 0).to(texture.dtype)
