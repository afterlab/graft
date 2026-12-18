"""The paint views of a mesh: orthographic cameras around the mesh normalised to [-1, 1]^3, and its normal and position maps.

The mesh's own frame is kept (y up, as the shape nodes write it); `front` names the axis the object faces, and azimuth 0
looks at that side. Default views: front, right, back, left, top, bottom. The geometry maps are what the multi-view UNet
is conditioned on: normals as (n + 1) / 2 (world space, or each camera's frame) and positions as (p + 1) / 2 of the
normalised mesh, both on z-up axes (`z_up`), with the convention's background outside the object.
"""

from __future__ import annotations

import graft as g
import torch

from graft_3d.bake import Camera, orbit_cameras, render_views
from graft_3d.hunyuan3d.paint.config import Conventions, background_value

KIND = "graft.mesh3d.hunyuan3d_paint_views"
DEFAULT_VIEWS = "0:0, 90:0, 180:0, 270:0, 0:90, 180:-90"
FRONT = {"+z": 0.0, "+x": 90.0, "-z": 180.0, "-x": 270.0}


def parse_views(text: str) -> list[tuple[float, float]]:
    """`"az:el, az:el, ..."` in degrees."""
    out = []
    for item in str(text).replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            az, el = (float(v) for v in item.split(":"))
        except ValueError as err:
            raise g.UserError(f"views: {item!r} is not azimuth:elevation in degrees (e.g. {DEFAULT_VIEWS!r})") from err
        if not -90.0 <= el <= 90.0:
            raise g.UserError(f"views: elevation {el} is outside -90..90")
        out.append((az, el))
    if not out:
        raise g.UserError("views: give at least one azimuth:elevation pair")
    return out


def normalisation(vertices: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Centre of the bounding box and the scale that maps its longest half-extent to 1."""
    lo, hi = vertices.amin(0), vertices.amax(0)
    half = float((hi - lo).max()) / 2.0
    if half <= 0:
        raise g.UserError("the mesh has no extent (all vertices at one point)")
    return (lo + hi) / 2.0, 1.0 / half


def cameras(pairs: list[tuple[float, float]], front: str, ortho_half: float) -> list[Camera]:
    if front not in FRONT:
        raise g.UserError(f"front must be one of {list(FRONT)}, got {front!r}")
    off = FRONT[front]
    return orbit_cameras([(az + off, el) for az, el in pairs], radius=3.0, ortho_half_height=float(ortho_half), near=0.1, far=10.0)


@g.opaque(KIND)
class PaintViews:
    """Cameras and geometry maps of one mesh for the paint model, and how the mesh was normalised (for the bake)."""

    def __init__(self, pairs: list[tuple[float, float]], front: str, ortho_half: float, center: torch.Tensor, scale: float,
                 normal: torch.Tensor, position: torch.Tensor, mask: torch.Tensor, points: torch.Tensor, conv: dict | None = None):
        self.pairs = [(float(a), float(e)) for a, e in pairs]
        self.front, self.ortho_half = str(front), float(ortho_half)
        self.center, self.scale = torch.as_tensor(center, dtype=torch.float32).cpu(), float(scale)
        self.normal = normal.float().cpu()  # [N, H, W, 3] 0..1 condition images
        self.position = position.float().cpu()  # [N, H, W, 3] 0..1 condition images
        self.mask = mask.bool().cpu()  # [N, H, W]
        self.points = points.float().cpu()  # [N, H, W, 3] normalised positions in the model's frame (-1..1, 0 outside)
        self.conv = dict(conv or {})

    @property
    def count(self) -> int:
        return len(self.pairs)

    @property
    def size(self) -> int:
        return int(self.mask.shape[-1])

    def cameras(self) -> list[Camera]:
        return cameras(self.pairs, self.front, self.ortho_half)

    def __repr__(self) -> str:
        return f"PaintViews({self.count} views at {self.size} px, front {self.front})"

    def to_bundle(self):
        return ({"center": self.center, "normal": self.normal, "position": self.position, "mask": self.mask.to(torch.uint8), "points": self.points},
                {"pairs": self.pairs, "front": self.front, "ortho_half": self.ortho_half, "scale": self.scale, "conv": self.conv})

    @classmethod
    def from_bundle(cls, tensors, meta):
        return cls([tuple(p) for p in meta["pairs"]], meta["front"], meta["ortho_half"], tensors["center"], meta["scale"], tensors["normal"],
                   tensors["position"], tensors["mask"].bool(), tensors["points"], meta.get("conv"))


@torch.no_grad()
def render(vertices: torch.Tensor, faces: torch.Tensor, pairs: list[tuple[float, float]], front: str, size: int, conv: Conventions,
           device: torch.device | str = "cpu") -> PaintViews:
    center, scale = normalisation(vertices.float())
    v = ((vertices.float() - center) * scale).to(device)
    cams = cameras(pairs, front, conv.ortho_half)
    views = render_views(v, faces.long().to(device), cams, size)
    mask = views.mask
    normal = views.normal
    if conv.normal_space == "view":
        rot = torch.stack([c.view[:3, :3].to(device) for c in cams])  # [N, 3, 3]
        normal = torch.einsum("nij,nhwj->nhwi", rot, normal)
    position = views.position
    if conv.frame == "z_up":
        position = z_up(position)
        normal = z_up(normal) if conv.normal_space == "world" else normal
    bg = background_value(conv)
    m = mask.unsqueeze(-1)
    normal_img = torch.where(m, normal * 0.5 + 0.5, torch.full_like(normal, bg)).clamp(0, 1)
    pos_img = torch.where(m, position * 0.5 + 0.5, torch.full_like(position, bg)).clamp(0, 1)
    points = torch.where(m, position, torch.zeros_like(position))
    return PaintViews(pairs, front, conv.ortho_half, center, scale, normal_img, pos_img, mask, points, conv.to_json())


def z_up(v: torch.Tensor) -> torch.Tensor:
    """[..., 3] y-up vectors in the paint model's z-up frame: (x, y, z) -> (x, -z, y)."""
    return torch.stack([v[..., 0], -v[..., 2], v[..., 1]], dim=-1)


def voxel_indices(points: torch.Tensor, mask: torch.Tensor, side: int, cells: int = 8) -> torch.Tensor:
    """[N, side*side, 3] voxel indices of each latent token on a (side cells)^3 grid over [-1, 1]^3: the mean position of the
    object pixels the token covers (0 where it covers none)."""
    n = points.shape[0]
    msk = mask.float().unsqueeze(1)
    part = torch.nn.functional.adaptive_avg_pool2d(msk, side)  # share of the token's pixels on the object
    pts = torch.nn.functional.adaptive_avg_pool2d((points * 0.5 + 0.5).permute(0, 3, 1, 2) * msk, side) / part.clamp(min=1e-6)
    top = side * cells - 1
    idx = (torch.where(part > 0, pts, torch.zeros_like(pts)) * top).round().clamp(0, top).long()
    return idx.permute(0, 2, 3, 1).reshape(n, side * side, 3)
