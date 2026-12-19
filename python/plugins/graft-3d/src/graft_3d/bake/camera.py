"""Cameras: OpenGL-style view and projection matrices and orbit view sets."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class Camera:
    """A camera as a 4x4 world-to-camera ``view`` matrix and a 4x4 ``proj`` matrix (OpenGL conventions)."""

    view: torch.Tensor
    proj: torch.Tensor

    @property
    def mvp(self) -> torch.Tensor:
        return self.proj @ self.view

    @property
    def is_ortho(self) -> bool:
        return bool(self.proj[3, 3] == 1.0)

    @property
    def eye(self) -> torch.Tensor:
        """Camera position in world space."""
        r = self.view[:3, :3]
        return -(r.T @ self.view[:3, 3])

    @property
    def forward(self) -> torch.Tensor:
        """Unit viewing direction in world space (the camera's -Z axis)."""
        return -self.view[2, :3]

    def to(self, device) -> "Camera":
        return Camera(self.view.to(device), self.proj.to(device))

    def clip(self, points: torch.Tensor) -> torch.Tensor:
        """[N, 3] world points to [N, 4] clip coordinates."""
        homo = torch.cat([points, torch.ones_like(points[:, :1])], dim=1)
        return homo @ self.mvp.T.to(points.dtype)

    def view_depth(self, points: torch.Tensor) -> torch.Tensor:
        """[N, 3] world points to their distance along the viewing direction."""
        return -(points @ self.view[2, :3].to(points.dtype) + self.view[2, 3].to(points.dtype))


def look_at(eye, target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0)) -> torch.Tensor:
    """World-to-camera matrix for a camera at ``eye`` looking at ``target``. A degenerate ``up`` is replaced."""
    eye = torch.as_tensor(eye, dtype=torch.float32)
    target = torch.as_tensor(target, dtype=torch.float32)
    up = torch.as_tensor(up, dtype=torch.float32)
    f = target - eye
    f = f / f.norm()
    if torch.linalg.cross(f, up).norm() < 1e-6:
        up = torch.tensor([0.0, 0.0, -1.0]) if f[1] < 0 else torch.tensor([0.0, 0.0, 1.0])
    s = torch.linalg.cross(f, up)
    s = s / s.norm()
    u = torch.linalg.cross(s, f)
    m = torch.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -(m[:3, :3] @ eye)
    return m


def perspective(fovy_deg: float, aspect: float = 1.0, near: float = 0.1, far: float = 100.0) -> torch.Tensor:
    t = 1.0 / math.tan(math.radians(fovy_deg) / 2.0)
    m = torch.zeros(4, 4)
    m[0, 0] = t / aspect
    m[1, 1] = t
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def orthographic(half_height: float, aspect: float = 1.0, near: float = 0.1, far: float = 100.0) -> torch.Tensor:
    """Orthographic projection showing [-half_height * aspect, +] x [-half_height, +] of the view plane."""
    m = torch.eye(4)
    m[0, 0] = 1.0 / (half_height * aspect)
    m[1, 1] = 1.0 / half_height
    m[2, 2] = -2.0 / (far - near)
    m[2, 3] = -(far + near) / (far - near)
    return m


SIX_VIEWS = ((0.0, 0.0), (90.0, 0.0), (180.0, 0.0), (270.0, 0.0), (0.0, 90.0), (0.0, -90.0))


def orbit_cameras(
    views=SIX_VIEWS,
    radius: float = 2.5,
    *,
    target=(0.0, 0.0, 0.0),
    ortho_half_height: float | None = None,
    fovy_deg: float = 40.0,
    aspect: float = 1.0,
    near: float = 0.1,
    far: float = 100.0,
) -> list[Camera]:
    """Cameras on a sphere around ``target``, one per (azimuth, elevation) pair in degrees.

    Azimuth 0 looks at the front (the camera sits on +Z), 90 from +X; elevation 90 looks down from +Y. The default
    set is front, right, back, left, top and bottom. With ``ortho_half_height`` the cameras are orthographic.
    """
    proj = (
        orthographic(ortho_half_height, aspect, near, far)
        if ortho_half_height is not None
        else perspective(fovy_deg, aspect, near, far)
    )
    tgt = torch.as_tensor(target, dtype=torch.float32)
    cams = []
    for az, el in views:
        a, e = math.radians(az), math.radians(el)
        eye = tgt + radius * torch.tensor([math.cos(e) * math.sin(a), math.sin(e), math.cos(e) * math.cos(a)])
        cams.append(Camera(look_at(eye, tgt), proj.clone()))
    return cams
