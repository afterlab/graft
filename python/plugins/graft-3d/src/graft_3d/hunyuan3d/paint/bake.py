"""Bake the generated views into UV textures: unwrap, back-project every view, fill unseen texels from the surface around them,
pad the seams.

Uses the in-tree bake module (graft_3d.bake): xatlas unwrap, the torch rasteriser and depth-tested back-projection with
cos^p view weights. The result is a Mesh with one index buffer, glTF UVs, a base-colour texture and (when the
metallic-roughness views are given) a metallic-roughness texture in glTF packing (G roughness, B metallic).
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from graft_3d.bake import back_project, fill_holes, fill_surface, pad_seams, uv_maps, uv_unwrap
from graft_3d.hunyuan3d.paint.views import PaintViews
from graft_3d.mesh.mesh import Mesh


def _fit(images: torch.Tensor, views: PaintViews, what: str) -> torch.Tensor:
    if images.ndim != 4 or images.shape[0] != views.count:
        raise ValueError(f"{what}: {views.count} views were rendered but {images.shape[0] if images.ndim == 4 else '?'} images were given; "
                         "wire the paint node's output (or an upscale of it, in the same order)")
    return images[..., :3].float()


@torch.no_grad()
def bake(mesh: Mesh, views: PaintViews, albedo: torch.Tensor, mr: torch.Tensor | None, *, size: int = 2048, cos_power: float = 4.0,
         front_weight: float = 1.0, device: torch.device | str = "cpu", progress: Callable[[str], None] | None = None) -> tuple[Mesh, dict]:
    """A textured copy of `mesh` (the mesh the views were rendered from) and a summary."""
    step = progress or (lambda _s: None)
    src = mesh.y_up()  # the views were rendered from the y-up frame
    verts = (src.vertices - views.center) * views.scale
    faces = src.faces
    step("unwrap")
    # xatlas ignores faces it reads as zero-area (FLT_EPSILON) and leaves each as a chart: scaled up for it, UVs do not change.
    unwrap = uv_unwrap(verts * 1000.0, faces, resolution=size, padding=max(2, size // 256))
    v = verts.to(device)
    f = faces.to(device)
    uvs, uv_faces = unwrap.uvs.to(device), unwrap.uv_faces.to(device)
    step("uv maps")
    maps = uv_maps(v, f, uvs, uv_faces, size)
    cams = views.cameras()
    alpha = views.mask.float().to(device)
    weights = [front_weight if k == 0 else 1.0 for k in range(views.count)]
    textures: dict[str, torch.Tensor] = {}
    coverage = 0.0
    for slot, imgs in (("base_color", albedo), ("metallic_roughness", mr)):
        if imgs is None:
            continue
        step(slot)
        imgs = _fit(imgs, views, slot).to(device)
        # generated views may be upscaled: the alpha follows them
        a = alpha
        if imgs.shape[1:3] != alpha.shape[1:]:
            a = torch.nn.functional.interpolate(alpha.unsqueeze(1), size=imgs.shape[1:3], mode="nearest")[:, 0]
        tex, weight = back_project(imgs, cams, v, f, maps, view_weights=weights, alpha=a, cos_power=cos_power,
                                   edge=max(1, imgs.shape[1] // views.size))
        seen = weight > 0
        coverage = float(seen.sum()) / max(1, int(maps.mask.sum()))
        padded, grown = pad_seams(fill_surface(tex, seen, maps), maps.mask, pixels=max(2, size // 256))
        textures[slot] = fill_holes(padded, grown).clamp(0, 1).cpu()
    (positions,) = unwrap.split(src.vertices)
    normals = unwrap.split(src.normals)[0] if src.normals is not None else None
    uv_gl = torch.stack([unwrap.uvs[:, 0], 1.0 - unwrap.uvs[:, 1]], dim=1).cpu()  # glTF: v down from the top row
    material = {"metallic_factor": 1.0 if "metallic_roughness" in textures else 0.0, "roughness_factor": 1.0}
    out = Mesh(positions.cpu(), unwrap.uv_faces.cpu(), normals=normals, uvs=uv_gl, textures=textures, material=material, up=src.up,
               name=f"{src.name}-textured")
    summary = {"charts": unwrap.charts, "atlas_utilization": round(unwrap.utilization, 4), "texture_size": size, "coverage": round(coverage, 4),
               "uv_vertices": int(unwrap.uvs.shape[0])}
    return out, summary
