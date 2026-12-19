"""Cameras and the pixel back-projection of Pixal3D (ported from TencentARC/Pixal3D
`trainers/flow_matching/mixins/image_conditioned_proj.py` and `inference.py`, MIT; see SOURCE.md).

The release works in Blender's convention: a z-up world, cameras that look down their -z axis with +y up, and the
horizontal field of view of a 32 mm sensor. The canonical front camera sits at `(0, -d, 0)` looking along +y. A voxel
`(x, y, z)` of a `grid`^3 lattice is the point `linspace(-1, 1, grid)` per axis, rotated into that world
(`(x, y, z) -> (x, -z, y)`) and scaled by `1 / (2 mesh_scale)`; it is projected through each view and its features are
sampled bilinearly (`grid_sample`, border padding) at the projected pixel.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

# The release's default horizontal field of view (radians), as in its pipeline and in the camera-less templates.
DEFAULT_FOV = 0.8575560450553894
_ROT = ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0))


def front(distance: float) -> torch.Tensor:
    """Camera-to-world matrix of the canonical front view at `distance`."""
    m = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, -2.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    m[1, 3] = -float(distance)
    return m


def focal_pixels(fov: torch.Tensor | float, resolution: int) -> torch.Tensor:
    """Focal length in pixels of a 32 mm-wide sensor with horizontal field of view `fov` (radians)."""
    return 16.0 / torch.tan(torch.as_tensor(fov, dtype=torch.float32) / 2.0) * resolution / 32.0


def distance_for_fov(fov: float, mesh_scale: float = 1.0, image_resolution: int = 512, extend_pixel: int = 0) -> float:
    """The front camera's distance at which the object's x extent fills the image (`inference.py` `distance_from_fov`)."""
    point = torch.tensor([-1.0, 0.0, 0.0]) @ torch.tensor(_ROT).T / mesh_scale / 2
    xw, yw = float(point[0]), float(point[1])
    x_ndc = (0 - extend_pixel) - image_resolution / 2.0
    return float(focal_pixels(fov, image_resolution)) * xw / x_ndc - yw


def _rot_z(deg: float) -> torch.Tensor:
    a = math.radians(deg)
    m = torch.eye(4)
    m[0, 0], m[0, 1], m[1, 0], m[1, 1] = math.cos(a), -math.sin(a), math.sin(a), math.cos(a)
    return m


def _rot_x(deg: float) -> torch.Tensor:
    a = math.radians(deg)
    m = torch.eye(4)
    m[1, 1], m[1, 2], m[2, 1], m[2, 2] = math.cos(a), -math.sin(a), math.sin(a), math.cos(a)
    return m


def orbit(azimuth: float, elevation: float, distance: float) -> torch.Tensor:
    """Camera-to-world matrix of a camera on the orbit of the front view: `azimuth` degrees about +z (90 = the camera on
    +x, as in the release's example views), `elevation` degrees above the horizon, looking at the origin."""
    return _rot_z(azimuth) @ _rot_x(-elevation) @ front(distance)


def relative(c2w: torch.Tensor) -> torch.Tensor:
    """The release's per-view projection matrices `F inv(C_0) C_i` (`compute_relative_calc_mat`): the main view (index 0)
    is snapped onto the front view at its own distance and every other view keeps its pose relative to it."""
    c2w = c2w.float()
    f = front(float(torch.linalg.norm(c2w[0, :3, 3])))
    return f[None] @ torch.linalg.inv(c2w[0])[None] @ c2w


def grid_points(grid: int, coords: torch.Tensor | None = None, mesh_scale: float = 1.0) -> torch.Tensor:
    """World points `[N, 3]` of the lattice cells `coords [N, 3]` (every cell in x, y, z order when None)."""
    lin = torch.linspace(-1, 1, grid)
    if coords is None:
        pts = torch.stack(torch.meshgrid(lin, lin, lin, indexing="ij"), dim=-1).reshape(-1, 3)
    else:
        pts = lin[coords.long().cpu()]
    return pts @ torch.tensor(_ROT).T / mesh_scale / 2


def project(points: torch.Tensor, c2w: torch.Tensor, fov: float, resolution: int) -> torch.Tensor:
    """`grid_sample` coordinates `[N, 2]` (x, y in -1..1) of world `points [N, 3]` seen by camera `c2w` with horizontal
    field of view `fov` in an image of `resolution` pixels (`project_points_to_image_batch`)."""
    w2c = torch.linalg.inv(c2w.float()).to(points.device)
    cam = torch.cat([points.float(), torch.ones_like(points[:, :1], dtype=torch.float32)], dim=-1) @ w2c.T
    f = focal_pixels(fov, resolution).to(points.device)
    x = f * cam[:, 0] / (-cam[:, 2] + 1e-8) + resolution / 2.0
    y = -(f * cam[:, 1] / (-cam[:, 2] + 1e-8)) + resolution / 2.0
    return (torch.stack([x, y], dim=-1) + 0.5) / resolution * 2 - 1


def sample(fmap: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """Bilinear features `[N, C]` of `fmap [1, C, H, W]` at `xy [N, 2]` (align_corners off, border padding)."""
    out = F.grid_sample(fmap, xy.to(fmap.dtype).view(1, -1, 1, 2), mode="bilinear", align_corners=False, padding_mode="border")
    return out[0, :, :, 0].T
