"""Backward-warp 2.5D camera: every output pixel finds where it came from in the still, given a depth map and a camera pose.
Disocclusions are never filled in: sampling clamps to the border, so edges are stretched."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

MOVES = ["dolly in", "dolly out", "truck left", "truck right", "pedestal up", "pedestal down", "orbit left", "orbit right",
         "push and sweep", "custom"]


def ease(t: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "smooth":
        return t * t * (3.0 - 2.0 * t)
    if kind == "ease in":
        return t * t
    if kind == "ease out":
        return 1.0 - (1.0 - t) * (1.0 - t)
    return t


def path(move: str, frames: int, *, amount: float, loop: str, easing: str, pivot: float, custom: tuple[float, ...]) -> torch.Tensor:
    """Per frame [tx, ty, tz, yaw, pitch] of the camera: translation in units of the nearest distance, angles in radians.
    Orbits swing around the point at depth pivot."""
    n = max(frames, 1)
    t = torch.linspace(0.0, 1.0, n, dtype=torch.float64) if n > 1 else torch.zeros(1, dtype=torch.float64)
    if loop == "ping-pong":
        t = 1.0 - (2.0 * t - 1.0).abs()
    elif loop == "loop":
        t = 0.5 - 0.5 * torch.cos(2.0 * math.pi * t)  # back to the start on the last frame
    e = ease(t, easing) if loop == "none" else t
    z = torch.zeros_like(e)
    a = float(amount)
    if move == "dolly in":
        p = torch.stack([z, z, e * a, z, z], 1)
    elif move == "dolly out":
        p = torch.stack([z, z, -e * a, z, z], 1)
    elif move == "truck left":
        p = torch.stack([-e * a, z, z, z, z], 1)
    elif move == "truck right":
        p = torch.stack([e * a, z, z, z, z], 1)
    elif move == "pedestal up":
        p = torch.stack([z, -e * a, z, z, z], 1)
    elif move == "pedestal down":
        p = torch.stack([z, e * a, z, z, z], 1)
    elif move in ("orbit left", "orbit right"):
        s = -1.0 if move == "orbit left" else 1.0
        ang = s * e * a  # amount is radians for orbits
        p = torch.stack([pivot * torch.sin(ang), z, pivot * (1.0 - torch.cos(ang)), -ang, z], 1)
    elif move == "push and sweep":
        p = torch.stack([e * a, z, e * a * 0.8, z, z], 1)
    elif move == "custom":
        tx, ty, tz, yaw = custom
        p = torch.stack([e * tx, e * ty, e * tz, e * yaw, z], 1)
    else:
        raise ValueError(f"unknown camera move {move}")
    return p.float()


def depth_of(m: torch.Tensor, far: float) -> torch.Tensor:
    """Map value 0..1 (near = 1) to scene depth, nearest = 1, farthest = far: linear in inverse depth like the maps themselves."""
    far = max(float(far), 1.05)
    return 1.0 / (1.0 / far + m.clamp(0.0, 1.0) * (1.0 - 1.0 / far))


def render(frame: torch.Tensor, near_map: torch.Tensor, pose: torch.Tensor, *, far: float, fov: float, size: tuple[int, int],
           zoom: float = 1.0, iterations: int = 4) -> torch.Tensor:
    """One output frame. frame [H, W, 3], near_map [H, W] (near = 1), pose [tx, ty, tz, yaw, pitch], size (out_w, out_h)."""
    h, w, _ = frame.shape
    out_w, out_h = size
    img = frame.permute(2, 0, 1)[None].float()
    zmap = depth_of(near_map, far)[None, None].float()
    half = math.tan(math.radians(fov) / 2.0)  # tangent at the horizontal half-width, square pixels
    sx = half
    sy = half * h / w  # the output keeps the still's aspect
    ys, xs = torch.meshgrid((torch.arange(out_h) + 0.5) / out_h * 2 - 1, (torch.arange(out_w) + 0.5) / out_w * 2 - 1, indexing="ij")
    rx, ry = xs * sx / zoom, ys * sy / zoom  # zoom narrows the output view, the still keeps its own
    tx, ty, tz, yaw, pitch = [float(v) for v in pose]
    cy_, sy_, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    # ray (rx, ry, 1) rotated by yaw (about y) then pitch (about x) into the still's camera frame
    x1, z1 = rx * cy_ + sy_, -rx * sy_ + cy_
    y2, z2 = ry * cp - z1 * sp, ry * sp + z1 * cp
    dx, dy, dz = x1, y2, z2
    zc = F.grid_sample(zmap, torch.stack([xs, ys], -1)[None], mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
    gx = gy = None
    for _ in range(max(iterations, 1)):
        px, py, pz = dx * zc + tx, dy * zc + ty, (dz * zc + tz).clamp(min=1e-3)
        gx, gy = (px / pz / sx).clamp(-1.0, 1.0), (py / pz / sy).clamp(-1.0, 1.0)
        grid = torch.stack([gx, gy], -1)[None]
        z0 = F.grid_sample(zmap, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
        zc = ((z0 - tz) / dz.clamp(min=1e-3)).clamp(min=0.05, max=far * 4.0)
    grid = torch.stack([gx, gy], -1)[None]
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)[0].permute(1, 2, 0).clamp(0.0, 1.0)
