"""Camera trajectories for Wan Fun Control-Camera (aigc-apps/VideoX-Fun `videox_fun/data/utils.py` `process_pose_params`,
`ray_condition`, `get_relative_pose` and `comfyui/camera_utils.py`, Apache-2.0; after CameraCtrl's RealEstate10K
convention).

A trajectory is one row per pixel frame, `[fx, fy, cx, cy, 0, 0, r00, r01, r02, t0, r10, ..., t2]`: intrinsics as
fractions of the frame and the world-to-camera matrix (3 x 4), as VideoX-Fun's camera nodes pass it (JSON). The
conditioning is the Plücker embedding of each pixel's ray relative to the first camera, `[6, F, H, W]` (moment, then
direction), folded per latent frame into `[24, T, H, W]` (the first frame repeated 4 times, as the latent's first frame).
"""

from __future__ import annotations

import json
import math

import torch

DEFAULT_FX, DEFAULT_FY, DEFAULT_CX, DEFAULT_CY = 0.474812461, 0.844111024, 0.5, 0.5
POSE_W, POSE_H = 1280, 720  # the frame the default intrinsics describe
BASE_T, BASE_ANGLE = 1.5, math.pi / 3
# Preset moves: rotation (x, y, z, in units of BASE_ANGLE) and translation (in units of BASE_T) at the end of the clip.
MOVES = {
    "static": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    "pan up": ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "pan down": ((0.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
    "pan left": ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
    "pan right": ((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0)),
    "zoom in": ((0.0, 0.0, 0.0), (0.0, 0.0, -2.0)),
    "zoom out": ((0.0, 0.0, 0.0), (0.0, 0.0, 2.0)),
    "rotate anticlockwise": ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0)),
    "rotate clockwise": ((0.0, 0.0, -1.0), (0.0, 0.0, 0.0)),
}


def _rotation(angles: tuple[float, float, float]) -> torch.Tensor:
    ax, ay, az = (torch.tensor(a, dtype=torch.float64) for a in angles)
    one, zero = torch.ones((), dtype=torch.float64), torch.zeros((), dtype=torch.float64)
    rx = torch.stack([one, zero, zero, zero, ax.cos(), -ax.sin(), zero, ax.sin(), ax.cos()]).view(3, 3)
    ry = torch.stack([ay.cos(), zero, ay.sin(), zero, one, zero, -ay.sin(), zero, ay.cos()]).view(3, 3)
    rz = torch.stack([az.cos(), -az.sin(), zero, az.sin(), az.cos(), zero, zero, zero, one]).view(3, 3)
    return rz @ ry @ rx


def preset(moves: list[str], frames: int, speed: float = 1.0, fx: float = DEFAULT_FX, fy: float = DEFAULT_FY,
           cx: float = DEFAULT_CX, cy: float = DEFAULT_CY) -> list[list[float]]:
    """Rows of a preset trajectory: the moves summed, frame i at i / frames of the way (VideoX-Fun's camera presets)."""
    angle, shift = torch.zeros(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64)
    for m in moves:
        a, s = MOVES[m]
        angle += torch.tensor(a, dtype=torch.float64)
        shift += torch.tensor(s, dtype=torch.float64)
    rows = []
    for i in range(frames):
        k = i / frames * speed
        r = _rotation(tuple(float(v) for v in k * BASE_ANGLE * angle))
        tr = k * BASE_T * shift
        rt = torch.cat([r, tr.view(3, 1)], dim=1)
        rows.append([fx, fy, cx, cy, 0.0, 0.0, *(float(v) for v in rt.reshape(-1))])
    return rows


def parse(text: str) -> list[list[float]]:
    """A trajectory from JSON (rows of 18 numbers) or from a RealEstate10K-style text (a header line, then rows of 19
    numbers starting with the frame time)."""
    text = text.strip()
    if text.startswith("["):
        rows = [[float(v) for v in row] for row in json.loads(text)]
    else:
        lines = [ln.split() for ln in text.splitlines()[1:] if ln.strip()]
        rows = [[float(v) for v in ln[1:]] for ln in lines]
    bad = [i for i, r in enumerate(rows) if len(r) != 18]
    if not rows or bad:
        raise ValueError(f"a camera trajectory has rows of 18 numbers (fx fy cx cy 0 0 and a 3x4 world-to-camera matrix); "
                         f"{'no rows' if not rows else f'row {bad[0]} has {len(rows[bad[0]])}'}")
    return rows


def poses(rows: list[list[float]] | torch.Tensor, width: int, height: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(intrinsics `[F, 4]` in pixels: fx, fy, cx, cy; camera-to-world `[F, 4, 4]` relative to the first camera), float64,
    the intrinsics refitted from the 1280 x 720 frame they describe to width x height (as upstream)."""
    p = torch.as_tensor(rows, dtype=torch.float64).cpu()
    fx, fy, cx, cy = p[:, 0].clone(), p[:, 1].clone(), p[:, 2], p[:, 3]
    if POSE_W / POSE_H > width / height:
        fx = (height * POSE_W / POSE_H) * fx / width
    else:
        fy = (width / (POSE_W / POSE_H)) * fy / height
    k = torch.stack([fx * width, fy * height, cx * width, cy * height], dim=1)
    w2c = torch.eye(4, dtype=torch.float64).repeat(len(p), 1, 1)
    w2c[:, :3, :] = p[:, 6:].reshape(-1, 3, 4)
    c2w = torch.linalg.inv(w2c)
    rel = torch.cat([torch.eye(4, dtype=torch.float64)[None], w2c[0] @ c2w[1:]], dim=0)  # first camera at the origin
    return k, rel


def plucker(rows: list[list[float]] | torch.Tensor, width: int, height: int, select: list[int] | None = None,
            device: torch.device | str = "cpu") -> torch.Tensor:
    """`[6, F, H, W]` float32: per pixel the ray moment (origin x direction) and the unit direction, relative to the first
    camera; `select` picks frames (indices into the trajectory, held at its last camera past its end)."""
    k, rel = poses(rows, width, height)
    idx = list(range(len(k))) if select is None else [min(max(0, i), len(k) - 1) for i in select]
    k, rel = k[idx].to(device, torch.float32), rel[idx].to(device, torch.float32)
    j, i = torch.meshgrid(torch.arange(height, device=device, dtype=torch.float32) + 0.5,
                          torch.arange(width, device=device, dtype=torch.float32) + 0.5, indexing="ij")
    i, j = i.reshape(1, -1), j.reshape(1, -1)
    d = torch.stack([(i - k[:, 2:3]) / k[:, 0:1], (j - k[:, 3:4]) / k[:, 1:2], torch.ones_like(i).expand(len(idx), -1)], dim=-1)
    d = d / d.norm(dim=-1, keepdim=True)
    d = d @ rel[:, :3, :3].transpose(-1, -2)  # [F, HW, 3]
    o = rel[:, :3, 3][:, None].expand_as(d)
    out = torch.cat([torch.cross(o, d, dim=-1), d], dim=-1)  # [F, HW, 6]
    return out.reshape(len(idx), height, width, 6).permute(3, 0, 1, 2).contiguous()


def latent_frame(rows: list[list[float]] | torch.Tensor, index: int, width: int, height: int,
                 device: torch.device | str = "cpu") -> torch.Tensor:
    """`[24, H, W]`: the rays of latent frame `index` (its 4 pixel frames side by side per channel; latent frame 0 is
    pixel frame 0 four times), the layout `fold` gives for one latent frame."""
    frames = [0, 0, 0, 0] if index == 0 else list(range(4 * index - 3, 4 * index + 1))
    rays = plucker(rows, width, height, frames, device)  # [6, 4, H, W]
    return rays.reshape(24, height, width)


def fold(rays: torch.Tensor, frames: int) -> torch.Tensor:  # the whole clip at once (reference layout; the network uses latent_frame)
    """`[6, F, H, W]` -> `[1, 24, T, H, W]` for a clip of `frames` (4n+1) pixel frames: the trajectory cut or held at its
    last camera to `frames`, the first frame repeated 4 times, each 4 consecutive frames' channels side by side
    (channel c x 4 + frame k)."""
    f = rays.shape[1]
    if f < frames:
        rays = torch.cat([rays, rays[:, -1:].expand(-1, frames - f, -1, -1)], dim=1)
    rays = rays[:, :frames]
    rays = torch.cat([rays[:, :1].repeat(1, 4, 1, 1), rays[:, 1:]], dim=1)  # [6, frames + 3, H, W]
    c, n, h, w = rays.shape
    return rays.view(c, n // 4, 4, h, w).permute(1, 0, 2, 3, 4).reshape(n // 4, c * 4, h, w).permute(1, 0, 2, 3).unsqueeze(0).contiguous()
