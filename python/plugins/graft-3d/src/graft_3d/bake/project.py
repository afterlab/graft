"""Texture space: UV position/normal maps, back-projection of view images into a texture, seam padding and hole fill."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from graft_3d.mesh.clean import add_at, connected

from .camera import Camera
from .raster import interpolate, rasterize
from .render import vertex_normals


FOLD = 25.0  # how hard it is for a colour to cross an inward fold, see fill_along
CORNERS_27 = torch.tensor([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])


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
    edge: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bake view images back into a texture.

    Each covered texel is projected into every view; it takes a view's colour when it is the visible surface there
    (its depth matches the view's depth buffer within ``depth_tol``, default 0.5 % of the mesh's bounding-box
    diagonal) and faces the camera. Views are blended with weight ``cos(normal, to-camera) ** cos_power`` times
    ``view_weights``; ``alpha`` [N, H, W] (e.g. a generated image's foreground mask) scales the weight per pixel. Within
    ``edge`` pixels of something nearer a view does not count: its picture mixes both there, and would print the outline of an
    arm on the body behind it.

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

        if edge > 0:
            vis_depth = -F.max_pool2d(-vis_depth[None, None], 2 * edge + 1, stride=1, padding=edge)[0, 0]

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


def fill_surface(texture: torch.Tensor, seen: torch.Tensor, maps: UVMaps, *, cells: int = 128, lag: int = 1) -> torch.Tensor:
    """Colour the covered texels no view saw from the seen surface around them in space.

    Neighbours in the atlas belong to unrelated charts, so a hole is not filled from there: the seen colours are averaged on
    grids of ``cells``^3, (cells/2)^3, ... over the mesh's bounds and a texel takes the finest one that has any near it. Surface
    that faces the same way (of six) is looked for ``lag`` grids earlier than the rest: a hidden part of a body is like the body
    around it, not like the arm before it.
    """
    covered = torch.nonzero(maps.mask.reshape(-1)).squeeze(1)
    known = seen.reshape(-1)[covered]
    if covered.numel() == 0 or not known.any() or known.all():
        return texture
    out = texture.reshape(-1, texture.shape[-1]).clone()
    position, normal = maps.position.reshape(-1, 3)[covered], maps.normal.reshape(-1, 3)[covered]
    lo, hi = position.amin(0), position.amax(0)
    position = (position - lo) / (hi - lo).max().clamp(min=1e-12)
    side = torch.cat([normal, -normal], dim=1).argmax(dim=1)
    missing = ~known

    def near(size: int, source: torch.Tensor, target: torch.Tensor) -> None:
        given, rest = torch.nonzero(source).squeeze(1), torch.nonzero(target).squeeze(1)
        if given.numel() == 0 or rest.numel() == 0:
            return
        at = (position[given] * size).long().clamp(0, size - 1)
        colors = out[covered[given]].float()
        total = add_at(torch.zeros(size**3, colors.shape[1] + 1, device=texture.device), (at[:, 2] * size + at[:, 1]) * size + at[:, 0],
                       torch.cat([colors, torch.ones_like(colors[:, :1])], dim=1))
        got = F.grid_sample(total.T.reshape(1, -1, size, size, size), (position[rest] * 2.0 - 1.0).view(1, 1, 1, -1, 3), mode="bilinear",
                            padding_mode="border", align_corners=False)[0, :, 0, 0].T
        hit = got[:, -1] > 1e-3
        out[covered[rest[hit]]] = (got[hit, :-1] / got[hit, -1:]).to(out.dtype)
        missing[rest[hit]] = False

    for step in range(cells.bit_length() + lag):
        if not bool(missing.any()):
            break
        if cells >> step:
            for k in range(6):
                near(cells >> step, known & (side == k), missing & (side == k))
        if step >= lag:
            near(cells >> (step - lag), known, missing)
    return out.view_as(texture)


def fill_along(texture: torch.Tensor, seen: torch.Tensor, maps: UVMaps, *, cells: int = 128, steps: int = 600) -> tuple[torch.Tensor, torch.Tensor]:
    """Colour the covered texels no view saw by carrying the seen colours along the surface.

    The surface is taken as small patches: the texels of one cell of a ``cells``^3 grid that face the same way (of six). Patches of
    neighbouring cells pass colours to each other, freely on flat ground and around an outward edge, hardly across an inward fold,
    where one part of an object ends and another begins. So the inside of a leg takes the colour of the leg's other sides and
    not that of the body above or of a foot that is nearer in space. Between the seen patches the colours are the smoothest there
    are (a harmonic function, at most ``steps`` steps of conjugate gradients).

    Returns the texture and the texels that have a colour now; parts of the surface without any seen texel keep none.
    """
    covered = torch.nonzero(maps.mask.reshape(-1)).squeeze(1)
    known = seen.reshape(-1)[covered]
    if covered.numel() == 0 or not known.any() or known.all():
        return texture, seen
    device, channels = texture.device, texture.shape[-1]
    out = texture.reshape(-1, channels).clone()
    position, normal = maps.position.reshape(-1, 3)[covered], maps.normal.reshape(-1, 3)[covered]
    low = position.amin(0)
    position = (position - low) / (position.amax(0) - low).max().clamp(min=1e-12) * (cells - 1) + 0.5
    span = cells + 2

    def keys(cell: torch.Tensor, side: torch.Tensor | int) -> torch.Tensor:
        return (((cell[:, 2] + 1) * span + cell[:, 1] + 1) * span + cell[:, 0] + 1) * 6 + side

    def find(wanted: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        row = torch.searchsorted(patches, wanted).clamp(max=patches.shape[0] - 1)
        return row, patches[row] == wanted

    cell, side = position.floor().long(), torch.cat([normal, -normal], dim=1).argmax(dim=1)
    patches, patch = torch.unique(keys(cell, side), return_inverse=True)
    one = torch.ones(covered.numel(), 1, device=device)
    total = add_at(torch.zeros(patches.shape[0], 8 + channels, device=device), patch,
                   torch.cat([position, normal, one, known[:, None], out[covered].float() * known[:, None]], 1).float())
    center, facing = total[:, :3] / total[:, 6:7], F.normalize(total[:, 3:6], dim=1)
    fixed = total[:, 7] >= 0.5 * total[:, 6]
    if not bool(fixed.any()):
        return texture, seen
    free = torch.nonzero(~fixed).squeeze(1)
    code = patches[free]
    home = torch.stack([code // 6 % span, code // 6 // span % span, code // 6 // span // span], 1) - 1
    rows, links, weights = [], [], []
    for move in CORNERS_27.to(device):
        for to in range(6):
            other, there = find(keys(home + move, to))
            there &= other != free
            a, b = free[there], other[there]
            way = center[b] - center[a]
            far = way.norm(dim=1).clamp(min=1e-3)
            fold = -((facing[b] - facing[a]) * way).sum(1) / far  # above 0: the surface folds inwards between the two
            rows.append(a), links.append(b), weights.append(torch.exp(-FOLD * fold.clamp(min=0)) / far.clamp(min=0.25))
    a, b, near = torch.cat(rows), torch.cat(links), torch.cat(weights)

    part = connected(torch.cat([a, b]), torch.cat([b, a]), patches.shape[0])
    reached = torch.zeros(patches.shape[0], dtype=torch.bool, device=device)
    reached[part[fixed]] = True
    reached = reached[part]
    loose = (reached & ~fixed)[:, None]
    diagonal = add_at(torch.zeros(patches.shape[0], 1, device=device), a, near[:, None]).clamp(min=1e-12)

    def around(x: torch.Tensor) -> torch.Tensor:
        return add_at(torch.zeros_like(x), a, x[b] * near[:, None])

    color = torch.where(fixed[:, None], total[:, 8:] / total[:, 7:8].clamp(min=1.0), 0.0)
    x = torch.where(loose, color[fixed].mean(0, keepdim=True), color)
    r = torch.where(loose, around(x) - diagonal * x, 0.0)
    z = r / diagonal
    p, rz = z, (r * z).sum(0)
    goal = rz * 1e-9
    for step in range(steps):
        if step % 25 == 0 and bool((rz <= goal).all()):
            break
        q = torch.where(loose, diagonal * p - around(p), 0.0)
        alpha = rz / (p * q).sum(0).clamp(min=1e-30)
        x, r = x + alpha * p, r - alpha * q
        z = r / diagonal
        rz, before = (r * z).sum(0), rz
        p = z + rz / before.clamp(min=1e-30) * p

    todo = torch.nonzero(~known & reached[patch]).squeeze(1)
    at = position[todo] - 0.5
    base = at.floor()
    blend = torch.cat([x[patch[todo]], torch.ones_like(one[todo])], 1) * 1e-3  # the texel's own patch, where no corner has one
    for corner in CORNERS_27.to(device)[(CORNERS_27 >= 0).all(1).to(device)]:
        row, there = find(keys((base + corner).long(), side[todo]))
        share = torch.where(corner.bool(), at - base, 1 - at + base).prod(1) * (there & reached[row])
        blend += torch.cat([x[row], torch.ones_like(one[todo])], 1) * share[:, None]
    out[covered[todo]] = (blend[:, :-1] / blend[:, -1:]).to(out.dtype)
    filled = seen.reshape(-1).clone()
    filled[covered[todo]] = True
    return out.view_as(texture), filled.view_as(seen)


def clean_edges(images: torch.Tensor, depth: torch.Tensor, width: int, *, tol: float, scale: int = 1) -> torch.Tensor:
    """View images whose colours stop mixing at the outlines: along an outline a painted picture blends the surface with what is
    behind it, and the bake would carry that onto the surface.

    Args:
        images: [N, H, W, C].
        depth: [N, H, W] distance along the viewing direction, infinite outside the object.
        width: pixels on each side of an outline (a step in depth above ``tol``, or the object's end) that are recoloured from
            the pixels farther in on the same surface; thin parts that have none keep their own colour.
        scale: pixels of the images per pixel of the width (upscaled images).
    """
    n, height, w_px, channels = images.shape
    out = []
    moves = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]

    def shifted(x: torch.Tensor, dy: int, dx: int, by: int) -> torch.Tensor:
        rows = (torch.arange(height, device=x.device) + dy * by).clamp(0, height - 1)
        cols = (torch.arange(w_px, device=x.device) + dx * by).clamp(0, w_px - 1)
        return x[rows][:, cols]

    for image, d in zip(images, depth):
        inside = torch.isfinite(d)
        d = torch.where(inside, d, torch.full_like(d, 1e9))
        inner = inside.clone()
        for ring in range(1, width + 1):
            for dy, dx in moves:
                inner &= (shifted(d, dy, dx, ring * scale) - d).abs() <= tol * ring
        have, color = inner, image
        for _ in range(width + 1):
            total, weight = torch.zeros_like(image), torch.zeros_like(d)
            for dy, dx in moves:
                w = (shifted(have, dy, dx, scale) & ((shifted(d, dy, dx, scale) - d).abs() <= tol)).to(image.dtype)
                total += shifted(color, dy, dx, scale) * w[..., None]
                weight += w
            new = inside & ~have & (weight > 0)
            color = torch.where(new[..., None], total / weight.clamp(min=1.0)[..., None], color)
            have = have | new
        out.append(color)
    return torch.stack(out)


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
