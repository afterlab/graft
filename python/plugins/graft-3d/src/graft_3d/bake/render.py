"""Multi-view rendering of a mesh: masks, depth, world positions and normals, UVs and textured colour."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from graft_3d.mesh.clean import add_at

from .camera import Camera
from .raster import interpolate, rasterize


@dataclass
class Views:
    """Per-view buffers, each with a leading view axis N. Empty pixels hold zeros (depth: 0)."""

    mask: torch.Tensor  # [N, H, W] bool
    tri_id: torch.Tensor  # [N, H, W] long, -1 where empty
    depth: torch.Tensor  # [N, H, W] distance along the viewing direction
    position: torch.Tensor  # [N, H, W, 3] world space
    normal: torch.Tensor  # [N, H, W, 3] world space, unit length
    uv: torch.Tensor | None = None  # [N, H, W, 2]
    color: torch.Tensor | None = None  # [N, H, W, C] texture sampled through uv


def vertex_normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Area-weighted vertex normals, [V, 3] unit length."""
    faces = faces.long()
    v = vertices[faces]
    fn = torch.linalg.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    n = add_at(torch.zeros_like(vertices), faces.reshape(-1), fn.repeat_interleave(3, dim=0))
    return F.normalize(n, dim=-1, eps=1e-12)


def sample_texture(texture: torch.Tensor, uv: torch.Tensor, mode: str = "bilinear") -> torch.Tensor:
    """Sample an [H, W, C] texture at [..., 2] UVs (v up, row 0 = v 1). Returns [..., C]."""
    lead = uv.shape[:-1]
    grid = uv.reshape(1, 1, -1, 2).to(texture.dtype)
    grid = torch.stack([grid[..., 0] * 2.0 - 1.0, 1.0 - grid[..., 1] * 2.0], dim=-1)
    img = texture.permute(2, 0, 1).unsqueeze(0)
    out = F.grid_sample(img, grid, mode=mode, padding_mode="border", align_corners=False)
    return out[0, :, 0].T.reshape(*lead, texture.shape[-1])


def render_views(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    cameras: list[Camera],
    height: int,
    width: int | None = None,
    *,
    normals: torch.Tensor | None = None,
    uvs: torch.Tensor | None = None,
    uv_faces: torch.Tensor | None = None,
    texture: torch.Tensor | None = None,
    max_pairs: int = 1 << 22,
) -> Views:
    """Render every camera's view of the mesh.

    ``normals`` default to area-weighted vertex normals. With ``uvs`` (and ``uv_faces``, defaulting to ``faces``) the
    UVs are interpolated; with a ``texture`` [Ht, Wt, C] it is sampled into ``color`` (texture projection).
    """
    width = width or height
    faces = faces.long()
    vertices = vertices.float()
    if normals is None:
        normals = vertex_normals(vertices, faces)
    if uvs is not None and uv_faces is None:
        uv_faces = faces
    out: dict[str, list] = {k: [] for k in ("mask", "tri_id", "depth", "position", "normal", "uv", "color")}
    for cam in cameras:
        cam = cam.to(vertices.device)
        tri_id, bary, _ = rasterize(cam.clip(vertices), faces, height, width, max_pairs=max_pairs)
        mask = tri_id >= 0
        pos = interpolate(vertices, faces, tri_id, bary)
        out["mask"].append(mask)
        out["tri_id"].append(tri_id)
        out["position"].append(pos)
        out["depth"].append(torch.where(mask, cam.view_depth(pos.reshape(-1, 3)).view(height, width), 0.0))
        out["normal"].append(F.normalize(interpolate(normals.float(), faces, tri_id, bary), dim=-1, eps=1e-12))
        if uvs is not None:
            uv = interpolate(uvs.float(), uv_faces, tri_id, bary)
            out["uv"].append(uv)
            if texture is not None:
                out["color"].append(sample_texture(texture, uv) * mask.unsqueeze(-1))
    stacked = {k: torch.stack(v) if v else None for k, v in out.items()}
    return Views(**stacked)
