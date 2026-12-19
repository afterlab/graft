"""A small CPU/GPU preview renderer for `Mesh`: posters and turntables without a graphics API.

Each triangle is sampled on a barycentric grid fine enough for about one sample per pixel of its projected edge, the
samples are projected through a perspective camera that frames the mesh's bounds, and a z-buffer keeps the nearest one per
pixel (an integer `amin` over depth and sample id, so the result is deterministic). Shading is two-sided Lambert from a
light near the camera plus ambient, over the base colour (base-colour texture through the UVs, else vertex colours, else the
material factor). Meant for previews; the mesh viewer and other tools read the written files.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from graft_3d.mesh.mesh import Mesh

MAX_SAMPLES = 6_000_000
MAX_GRID = 512
ID_BITS = 40  # of the z-buffer's 63: the sample id below 22 bits of depth. Millions of faces give tens of millions of samples


def _rotation(yaw: float, pitch: float) -> torch.Tensor:
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    ry = torch.tensor([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    return rx @ ry


def _bary(k: int, device: torch.device) -> torch.Tensor:
    i, j = torch.meshgrid(torch.arange(k + 1, device=device), torch.arange(k + 1, device=device), indexing="ij")
    keep = (i + j) <= k
    w1, w2 = i[keep].float() / k, j[keep].float() / k
    return torch.stack([1 - w1 - w2, w1, w2], dim=1)


@torch.no_grad()
def render(mesh: Mesh, *, width: int = 512, height: int = 512, yaw: float = 30.0, pitch: float = 20.0, fov: float = 35.0,
           background: tuple[float, float, float] = (0.13, 0.13, 0.14), device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """`(rgb [H, W, 3], alpha [H, W])` of one view; yaw turns about the up axis, pitch looks down from above."""
    device = torch.device(device)
    bg = torch.tensor(background, dtype=torch.float32, device=device)
    rgb = bg.expand(height, width, 3).clone()
    alpha = torch.zeros(height, width, device=device)
    mesh = mesh.y_up()
    if mesh.num_faces == 0:
        return rgb.cpu(), alpha.cpu()
    lo, hi = mesh.bounds()
    center = (lo + hi) / 2
    v = (mesh.vertices - center).to(device)
    radius = float(v.norm(dim=1).max().clamp_min(1e-6))
    rot = _rotation(yaw, pitch).to(device)
    p = v @ rot.T
    tan = math.tan(math.radians(fov) / 2)
    aspect = width / height
    dist = radius / math.sin(math.radians(fov) / 2) * 1.05 / min(1.0, aspect)
    depth = dist - p[:, 2]
    px = (p[:, 0] / (depth * tan * aspect) * 0.5 + 0.5) * width
    py = (0.5 - p[:, 1] / (depth * tan) * 0.5) * height
    faces = mesh.faces.to(device)
    scr = torch.stack([px, py], dim=1)[faces]  # [F, 3, 2]
    edge = torch.stack([(scr[:, 0] - scr[:, 1]).norm(dim=1), (scr[:, 1] - scr[:, 2]).norm(dim=1), (scr[:, 2] - scr[:, 0]).norm(dim=1)], 1).amax(1)
    k = (edge * 1.3).ceil().clamp(1, MAX_GRID).long()
    total = ((k + 1) * (k + 2) // 2).sum().item()
    if total > MAX_SAMPLES:
        k = (k.float() * math.sqrt(MAX_SAMPLES / total)).ceil().clamp(1, MAX_GRID).long()

    fnorm = F.normalize(torch.linalg.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]]), dim=1)
    light = F.normalize(torch.tensor([0.35, 0.55, 1.0], device=device), dim=0)
    shade = fnorm @ light
    shade = shade.abs() * 0.72 + 0.28

    tri_ids, bary_all, key_all, zq_all = [], [], [], []
    zmin, zmax = float(depth.min()), float(depth.max())
    span = max(zmax - zmin, 1e-9)
    for kk in torch.unique(k).tolist():
        tris = torch.nonzero(k == kk).squeeze(1)
        bary = _bary(int(kk), device)  # [P, 3]
        pts = torch.einsum("pk,tkc->tpc", bary, scr[tris])  # [T, P, 2]
        z = torch.einsum("pk,tk->tp", bary, depth[faces[tris]])
        ix, iy = pts[..., 0].floor().long(), pts[..., 1].floor().long()
        inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        t_idx = tris[:, None].expand_as(ix)[inside]
        b_idx = torch.arange(bary.shape[0], device=device)[None].expand_as(ix)[inside]
        tri_ids.append(t_idx)
        bary_all.append(bary[b_idx])
        key_all.append(iy[inside] * width + ix[inside])
        zq_all.append(((z[inside] - zmin) / span * ((1 << 22) - 1)).long())
    tri = torch.cat(tri_ids)
    if tri.numel() == 0:
        return rgb.cpu(), alpha.cpu()
    bary = torch.cat(bary_all)
    key = torch.cat(key_all)
    sample = torch.arange(tri.numel(), device=device)
    composite = (torch.cat(zq_all) << ID_BITS) | sample
    best = torch.full((height * width,), torch.iinfo(torch.int64).max, dtype=torch.int64, device=device)
    best.scatter_reduce_(0, key, composite, reduce="amin")
    hit = best != torch.iinfo(torch.int64).max
    win = best[hit] & ((1 << ID_BITS) - 1)
    wt, wb = tri[win], bary[win]

    base = torch.tensor(mesh.material["base_color_factor"][:3], dtype=torch.float32, device=device)
    if "base_color" in mesh.textures and mesh.uvs is not None:
        uv = torch.einsum("nk,nkc->nc", wb, mesh.uvs.to(device)[faces[wt]])
        tex = mesh.textures["base_color"].to(device)[..., :3].permute(2, 0, 1)[None]
        grid = (uv * 2 - 1)[None, None]
        color = F.grid_sample(tex, grid, mode="bilinear", align_corners=False, padding_mode="border")[0, :, 0].T * base
    elif mesh.colors is not None:
        color = torch.einsum("nk,nkc->nc", wb, mesh.colors.to(device)[faces[wt]][..., :3])
    else:
        color = base.expand(wt.shape[0], 3) * 0.8
    lit = (color * shade[wt][:, None]).clamp(0, 1)
    flat = rgb.view(-1, 3)
    flat[hit] = lit
    alpha.view(-1)[hit] = 1.0
    return rgb.cpu(), alpha.cpu()


def turntable(mesh: Mesh, *, frames: int, width: int, height: int, pitch: float, fov: float, start: float = 30.0,
              background: tuple[float, float, float] = (0.13, 0.13, 0.14), device: torch.device | str = "cpu",
              check=None) -> tuple[torch.Tensor, torch.Tensor]:
    """`frames` views evenly around the up axis: `([N, H, W, 3], [N, H, W])`."""
    out, masks = [], []
    for i in range(frames):
        img, a = render(mesh, width=width, height=height, yaw=start + 360.0 * i / frames, pitch=pitch, fov=fov, background=background, device=device)
        out.append(img)
        masks.append(a)
        if check is not None:
            check(i)
    return torch.stack(out), torch.stack(masks)
