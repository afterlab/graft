"""Cameras for splat training and its renders: turning `Cameras` values into rasteriser cameras, poses between poses, the subject
frame of an orbit (up, front, centre, distance) and look-at cameras around it.

The subject frame and the look-at cameras follow tazmannner/ComfyUI-H3-Splat (MIT; behaviour, see SOURCE.md): up is the mean of the
first video's camera up vectors (OpenCV's -y), the front is the horizontal direction from the subject to the first camera, the
distance the median camera distance of the first video, and a camera at azimuth `az` (degrees, turning from the front towards the
front view's right, so the subject's own right side is seen from 270) and elevation `el` looks at the centre with the image's up
along the scene's up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from graft_3d.splat.rasterize import Camera
from graft_core.toolkit.cameras import Cameras


def camera(cams: Cameras, i: int, *, width: int | None = None, height: int | None = None, viewmat: torch.Tensor | None = None) -> Camera:
    """Frame `i`'s camera for the rasteriser, at `width` x `height` (default the frames' size)."""
    w, h = width or cams.width, height or cams.height
    k = cams.scaled(w, h)[i]
    return Camera(cams.viewmats[i] if viewmat is None else viewmat, float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]), w, h)


def rodrigues(a: torch.Tensor) -> torch.Tensor:
    """The rotation of the axis-angle vector `a` (differentiable; H3-Splat's pose refinement)."""
    th = a.norm() + 1e-12
    k = a / th
    z = torch.zeros((), device=a.device, dtype=a.dtype)
    kx = torch.stack([torch.stack([z, -k[2], k[1]]), torch.stack([k[2], z, -k[0]]), torch.stack([-k[1], k[0], z])])
    return torch.eye(3, device=a.device, dtype=a.dtype) + torch.sin(th) * kx + (1 - torch.cos(th)) * kx @ kx


def between(va: torch.Tensor, vb: torch.Tensor, t: float) -> torch.Tensor:
    """The world-to-camera matrix `t` of the way from `va` to `vb`: rotation by slerp, centre on the line."""
    if t <= 0:
        return va.clone()
    ra, rb = va[:3, :3].double(), vb[:3, :3].double()
    ca, cb = -ra.T @ va[:3, 3].double(), -rb.T @ vb[:3, 3].double()
    rel = rb @ ra.T
    ang = torch.arccos(((torch.trace(rel) - 1) / 2).clamp(-1 + 1e-12, 1 - 1e-12))
    if float(ang) < 1e-9:
        r = ra
    else:
        axis = torch.stack([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]]) / (2 * torch.sin(ang))
        r = rodrigues(axis * ang * t) @ ra
    out = torch.eye(4, dtype=torch.float64)
    out[:3, :3], out[:3, 3] = r, -r @ (ca * (1 - t) + cb * t)
    return out.to(va.dtype)


def resample(viewmats: torch.Tensor, count: int) -> torch.Tensor:
    """`count` world-to-camera matrices evenly along a trajectory of `viewmats` (first to last)."""
    n = len(viewmats)
    out = []
    for i in range(count):
        f = (n - 1) * i / max(1, count - 1)
        a = min(int(math.floor(f)), n - 1)
        b = min(a + 1, n - 1)
        out.append(between(viewmats[a], viewmats[b], f - a))
    return torch.stack(out)


@dataclass
class Frame:
    """The subject frame of an orbit: centre, up, front (from the subject to the first camera, level), right, distance."""

    centre: torch.Tensor
    up: torch.Tensor
    front: torch.Tensor
    right: torch.Tensor
    distance: float


def subject_frame(cams: Cameras, centre: torch.Tensor) -> Frame:
    """H3-Splat's frame from the first video's cameras around `centre`."""
    v = cams.viewmats[: cams.groups[0]].double()
    c = cams.centres()[: cams.groups[0]].double()
    up = -v[:, 1, :3].mean(0)
    up = up / up.norm()
    centre = centre.double()
    v0 = c[0] - centre
    front = v0 - (v0 @ up) * up
    if float(front.norm()) < 1e-9:
        raise ValueError("the first camera is straight above or below the subject; the front is not defined")
    front = front / front.norm()
    right = torch.linalg.cross(up, front)
    return Frame(centre, up, front, right, float((c - centre).norm(dim=1).median()))


def look_at(frame: Frame, az: float, el: float, distance: float | None = None, target: torch.Tensor | None = None) -> torch.Tensor:
    """World-to-camera (OpenCV) of a camera at azimuth `az` and elevation `el` (degrees) round `target`, looking at it (the
    H3-Splat cam_mat: past 86 degrees the image's up turns to the far side so the camera can look straight down)."""
    t = frame.centre if target is None else target.double()
    a, e = math.radians(az), math.radians(max(-88.0, min(88.0, el)))
    hz = math.cos(a) * frame.front + math.sin(a) * frame.right
    pos = t + (frame.distance if distance is None else distance) * (math.cos(e) * hz + math.sin(e) * frame.up)
    z = t - pos
    z = z / z.norm()
    ref = frame.up if abs(el) < 86.0 else -hz
    x = torch.linalg.cross(z, ref)
    x = x / x.norm()
    y = torch.linalg.cross(z, x)
    m = torch.eye(4, dtype=torch.float64)
    m[:3, :3] = torch.stack([x, y, z])
    m[:3, 3] = -m[:3, :3] @ pos
    return m.float()


def azimuths(frame: Frame, centres: torch.Tensor) -> torch.Tensor:
    """The azimuth (degrees, 0..360, as look_at counts it) of camera centres; the subject's own right side is seen from 270."""
    d = centres.double() - frame.centre
    return torch.rad2deg(torch.atan2(d @ frame.right, d @ frame.front)) % 360
