"""TRELLIS.2 O-Voxel to a textured, UV-mapped mesh: the release's GLB export (o-voxel `postprocess.to_glb`, MIT) in
plain torch plus xatlas, without its CUDA mesh library or nvdiffrast.

Steps, as the release's default (non-remesh) path: the dual-grid surface is cleaned (degenerate, duplicate and
non-manifold faces), wound consistently and outwards, small holes are filled; it is simplified to three times the face
target, cleaned again (floaters removed, holes filled), simplified to the target and cleaned; xatlas unwraps it into one
atlas; every covered texel of the atlas is rasterised to its surface point (graft_3d.bake), and the O-Voxel's PBR
attributes are read there by trilinear interpolation over the occupied cells; texels outside the charts are filled
(push-pull) so filtering never reads background. Base colour + alpha and metallic-roughness (glTF packing) become the
two textures.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import torch

from graft_3d.bake import fill_holes as fill_texture
from graft_3d.bake import uv_maps, uv_unwrap, vertex_normals
from graft_3d.mesh import clean
from graft_3d.mesh.mesh import Mesh
from graft_3d.mesh.simplify import simplify
from graft_3d.trellis2.ovoxel import OVoxel, dual_grid_mesh
from graft_3d.trellis2.sc_vae import PBR_LAYOUT
from graft_3d.trellis2.sparse import CellIndex

CORNERS = torch.tensor([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=torch.long)
# Offsets searched, nearest first, for points whose eight neighbouring cells are all empty.
NEAR = sorted(((i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)), key=lambda o: (o[0] ** 2 + o[1] ** 2 + o[2] ** 2, o))
CHUNK = 1 << 20


@dataclass
class ExportOptions:
    target_faces: int = 500_000
    texture_size: int = 2048
    fill_holes: float = 0.03  # largest hole perimeter filled, in object units (the unit cube)
    min_part_area: float = 1e-5  # smallest connected part kept, in object units squared
    double_sided: bool = True
    padding: int = 4  # texels between charts


def sample_attrs(ov: OVoxel, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """PBR attributes `[N, 6]` at unit-cube points by trilinear interpolation over the occupied cells (empty cells get no
    weight), else from the nearest occupied cell within two cells; and whether a value was found `[N]`."""
    device = points.device
    index = CellIndex(ov.coords.to(device))
    attrs = ov.attrs.to(device)
    out = torch.zeros(points.shape[0], attrs.shape[1], device=device)
    found = torch.zeros(points.shape[0], dtype=torch.bool, device=device)
    corners = CORNERS.to(device)
    for s in range(0, points.shape[0], CHUNK):
        p = (points[s : s + CHUNK].float() + 0.5) * ov.resolution - 0.5  # cell-centre coordinates
        base = p.floor()
        t = p - base
        base = base.long()
        acc = torch.zeros(p.shape[0], attrs.shape[1], device=device)
        wsum = torch.zeros(p.shape[0], device=device)
        for c in corners:
            row = index(base + c)
            w = torch.where(c.bool(), t, 1 - t).prod(dim=1) * (row >= 0)
            acc += w[:, None] * attrs[row.clamp(min=0)]
            wsum += w
        ok = wsum > 1e-6
        val = acc / wsum.clamp(min=1e-6)[:, None]
        if not bool(ok.all()):
            miss = torch.nonzero(~ok).squeeze(1)
            near = p[miss].round().long()
            for o in NEAR:
                if miss.numel() == 0:
                    break
                row = index(near + torch.tensor(o, device=device))
                hit = row >= 0
                val[miss[hit]] = attrs[row[hit]]
                ok[miss[hit]] = True
                miss, near = miss[~hit], near[~hit]
        out[s : s + CHUNK], found[s : s + CHUNK] = val, ok
    return out, found


def surface(ov: OVoxel, opts: ExportOptions, device: torch.device | str, log: Callable[[str], None] = print,
            check: Callable[[], None] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The cleaned, consistently wound and simplified surface of the O-Voxel (unit cube, z up)."""
    start = time.perf_counter()
    v, f = dual_grid_mesh(ov, device)
    v, f = v.to(device), f.to(device)
    raw = f.shape[0]
    f = clean.clean(v, f)
    f = clean.unify_orientation(v, f, check=(lambda: check()) if check else None)
    v, f, _ = clean.fill_holes(v, f, opts.fill_holes)
    log(f"surface: {raw} dual-grid faces, {f.shape[0]} after clean-up and hole filling ({clean.boundary_edge_count(f, v.shape[0])} open edges), "
        f"{time.perf_counter() - start:.1f} s")
    start = time.perf_counter()

    def progress(n: int, r: int) -> None:
        if check is not None:
            check()

    target = max(int(opts.target_faces), 4)
    if f.shape[0] > 3 * target:
        v, f, _ = simplify(v, f, 3 * target, check=progress)
    f = clean.clean(v, f, min_area=opts.min_part_area)
    v, f, _ = clean.fill_holes(v, f, opts.fill_holes)
    if f.shape[0] > target:
        v, f, _ = simplify(v, f, target, check=progress)
    f = clean.clean(v, f, min_area=opts.min_part_area)
    f = clean.unify_orientation(v, f)
    v, f = clean.compact(v, f)
    f = clean.drop_degenerate(v, f, min_area=1e-14)
    v, f = clean.compact(v, f)
    if f.shape[0] == 0:
        raise ValueError("nothing is left of the surface after clean-up")
    log(f"simplified: {v.shape[0]} vertices, {f.shape[0]} faces (target {target}), "
        f"{clean.boundary_edge_count(f, v.shape[0])} open edges, {time.perf_counter() - start:.1f} s")
    return v.float(), f


def textured_mesh(ov: OVoxel, opts: ExportOptions | None = None, device: torch.device | str = "cpu", log: Callable[[str], None] = print,
                  check: Callable[[], None] | None = None) -> Mesh:
    """The O-Voxel as a z-up `Mesh`: simplified surface, vertex normals and, with PBR attributes, a UV atlas with the
    base colour (sRGB) + alpha and metallic-roughness textures."""
    opts = opts or ExportOptions()
    v, f = surface(ov, opts, device, log, check)
    normals = vertex_normals(v, f)
    material = {"metallic_factor": 1.0, "roughness_factor": 1.0, "alpha_mode": "OPAQUE", "double_sided": bool(opts.double_sided)}
    if ov.attrs is None:
        return Mesh(v.cpu(), f.cpu(), normals=normals.cpu(), material={**material, "metallic_factor": 0.0}, up="z", name="trellis2")
    size = int(opts.texture_size)
    start = time.perf_counter()
    # xatlas ignores faces it reads as zero-area (FLT_EPSILON); the unit cube is scaled up for it, UVs do not change.
    atlas = uv_unwrap((v * 1000.0).cpu(), f.cpu(), resolution=size, padding=int(opts.padding), normals=normals.cpu())
    unwrapped = time.perf_counter() - start
    if check is not None:
        check()
    start = time.perf_counter()
    vmap = atlas.vmap.to(device)
    sv, sn = v[vmap], normals[vmap]
    uvs, uf = atlas.uvs.to(device), atlas.uv_faces.to(device)
    maps = uv_maps(sv, uf, uvs, None, size, normals=sn)
    texels = maps.mask
    values, found = sample_attrs(ov, maps.position[texels])
    tex = torch.zeros(size, size, values.shape[1], device=device)
    tex[texels] = values.clamp(0, 1)
    valid = texels.clone()
    valid[texels] = found
    tex = fill_texture(tex, valid).clamp(0, 1)
    (c0, c1), (m0, m1), (r0, r1), (a0, a1) = (PBR_LAYOUT[k] for k in ("base_color", "metallic", "roughness", "alpha"))
    base = torch.cat([tex[..., c0:c1], tex[..., a0:a1]], dim=-1)
    mr = torch.cat([torch.zeros_like(tex[..., m0:m1]), tex[..., r0:r1], tex[..., m0:m1]], dim=-1)
    log(f"atlas: {atlas.charts} charts, {100 * atlas.utilization:.1f}% of {size}x{size} used, {int(texels.sum())} texels baked "
        f"({int((texels & ~valid).sum())} beyond two cells of any voxel, filled); "
        f"unwrap {unwrapped:.1f} s, bake {time.perf_counter() - start:.1f} s")
    gl_uv = torch.stack([uvs[:, 0], 1.0 - uvs[:, 1]], dim=1)  # glTF: v down from the top row
    return Mesh(sv.cpu(), uf.cpu(), normals=sn.cpu(), uvs=gl_uv.cpu(), textures={"base_color": base.cpu(), "metallic_roughness": mr.cpu()},
                material=material, up="z", name="trellis2")
