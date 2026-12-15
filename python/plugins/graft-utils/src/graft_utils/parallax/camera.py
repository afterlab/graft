"""2.5D camera: the still is splatted, nearest surface first (z-buffer), to where a moved camera sees it, given a depth map and a
camera pose. Disocclusions are never painted in: the far-side neighbour is stretched across them, so edges are stretched."""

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


def _to_view(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, pose: tuple[float, ...]) -> tuple[torch.Tensor, ...]:
    """Still-camera points (x, y, z) into the moved camera's frame: translate by -t, then undo pitch (about x) and yaw (about y)."""
    tx, ty, tz, yaw, pitch = pose
    cy_, sy_, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    x, y, z = x - tx, y - ty, z - tz
    y, z = y * cp + z * sp, -y * sp + z * cp
    return x * cy_ - z * sy_, y, x * sy_ + z * cy_


def _fill_line(color: torch.Tensor, depth: torch.Tensor, valid: torch.Tensor) -> None:
    """Fill holes along each row in place from the nearer covered pixel on the far side: of the covered neighbours to the left
    and right, the one with the larger depth (the background) is stretched across the gap, never the foreground."""
    h, w = valid.shape
    idx = torch.arange(w).expand(h, w)
    left = torch.where(valid, idx, -1).cummax(dim=1).values
    right = torch.flip(torch.cummin(torch.flip(torch.where(valid, idx, w), [1]), dim=1).values, [1])
    has_l, has_r = left >= 0, right < w
    li, ri = left.clamp(0, w - 1), right.clamp(0, w - 1)
    dl = torch.where(has_l, depth.gather(1, li), torch.full_like(depth, -1.0))
    dr = torch.where(has_r, depth.gather(1, ri), torch.full_like(depth, -1.0))
    src = torch.where(dl >= dr, li, ri)
    hole = ~valid & (has_l | has_r)
    pick = src[hole]
    rows = torch.nonzero(hole, as_tuple=True)[0]
    color[hole] = color[rows, pick]
    depth[hole] = depth[rows, pick]
    valid |= hole


EDGE_STEP = 0.08  # near-map difference inside one window that counts as a depth edge


def snap_edges(near_map: torch.Tensor) -> torch.Tensor:
    """Snap the soft ramp a depth model draws across an object edge to the nearer of the two sides, so edge pixels travel with
    their foreground or their background instead of being smeared as streaks across the gap between them."""
    h, w = near_map.shape
    k = max(3, int(round(0.012 * min(h, w))) | 1)
    # an opening first: the thin overshoot ridge that upsampling leaves along an edge would otherwise become the edge's depth
    r = max(3, k // 2 | 1)
    m = F.max_pool2d(-F.max_pool2d(-near_map[None, None], r, 1, r // 2), r, 1, r // 2)
    hi = F.max_pool2d(m, k, 1, k // 2)[0, 0]
    lo = -F.max_pool2d(-m, k, 1, k // 2)[0, 0]
    # the colour edge sits on the background side of the depth model's soft ramp: give the foreground the upper two thirds
    snapped = torch.where(near_map - lo < (hi - lo) * 0.35, lo, hi)
    return torch.where(hi - lo > EDGE_STEP, snapped, near_map)


def render(frame: torch.Tensor, near_map: torch.Tensor, pose: torch.Tensor, *, far: float, fov: float, size: tuple[int, int],
           zoom: float = 1.0, iterations: int = 4) -> torch.Tensor:
    """One output frame. frame [H, W, 3], near_map [H, W] (near = 1), pose [tx, ty, tz, yaw, pitch], size (out_w, out_h).

    Depth-ordered forward splat: every still pixel goes to where the moved camera sees it, bilinearly onto its four target
    pixels; a z-buffer keeps the nearest surface per target pixel, so a foreground pixel is never shown twice and the
    background never shows through it. Magnified moves splat a supersampled still so no cracks open. Disocclusion holes are
    then stretched from the far-side neighbour along the parallax direction. `iterations` is kept for older callers."""
    h, w, _ = frame.shape
    out_w, out_h = size
    p = tuple(float(v) for v in pose)
    half = math.tan(math.radians(fov) / 2.0)  # tangent at the horizontal half-width, square pixels
    sx, sy = half, half * h / w  # the output keeps the still's aspect
    zoom = max(float(zoom), 1e-3)
    z_still = depth_of(snap_edges(near_map.float()), far)

    def project(xn: torch.Tensor, yn: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x1, y1, z1 = _to_view(xn * sx * z, yn * sy * z, z, p)
        zc = z1.clamp(min=1e-6)
        return ((x1 / zc / sx * zoom) + 1.0) * 0.5 * out_w - 0.5, ((y1 / zc / sy * zoom) + 1.0) * 0.5 * out_h - 0.5, z1

    # supersample when the move magnifies (dolly in, zoom): spacing above ~1.4 px would leave cracks between splats
    _, _, zp = project(torch.zeros(1), torch.zeros(1), z_still.min().reshape(1))
    mag = zoom * (out_w / w) * float(z_still.min()) / max(float(zp[0]), 1e-3)
    s = 1 if mag <= 1.4 else min(math.ceil(mag), 3)
    img = frame[..., :3].float()
    zs = z_still
    if s > 1:
        img = F.interpolate(img.permute(2, 0, 1)[None], scale_factor=s, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        zs = F.interpolate(zs[None, None], scale_factor=s, mode="nearest")[0, 0]
    hs, ws = zs.shape
    yn, xn = torch.meshgrid((torch.arange(hs) + 0.5) / hs * 2 - 1, (torch.arange(ws) + 0.5) / ws * 2 - 1, indexing="ij")
    px, py, pz = project(xn.reshape(-1), yn.reshape(-1), zs.reshape(-1))
    cols = img.reshape(-1, 3)
    keep = (pz > 1e-3) & (px > -1.0) & (px < out_w) & (py > -1.0) & (py < out_h)
    px, py, pz, cols = px[keep], py[keep], pz[keep], cols[keep]
    x0, y0 = px.floor(), py.floor()
    fx, fy = px - x0, py - y0
    x0, y0 = x0.long(), y0.long()
    n_out = out_w * out_h
    idx_l, w_l = [], []
    for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx, y0 + dy
        inside = (xi >= 0) & (xi < out_w) & (yi >= 0) & (yi < out_h)
        idx_l.append(torch.where(inside, yi * out_w + xi, n_out))  # n_out = a dump slot
        w_l.append(torch.where(inside, wt, torch.zeros_like(wt)))
    idx, wts = torch.cat(idx_l), torch.cat(w_l)
    zz, cc = pz.repeat(4), cols.repeat(4, 1)
    # z-buffer from the contributions that sit close to the pixel (a far corner of a neighbour's footprint does not own it)
    zbuf = torch.full((n_out + 1,), float("inf"))
    strong = wts > 0.05
    zbuf.scatter_reduce_(0, idx[strong], zz[strong], reduce="amin")
    front = (zz <= zbuf[idx] * 1.03) & (wts > 0)
    wsum = torch.zeros(n_out + 1).index_add_(0, idx[front], wts[front])
    csum = torch.zeros(n_out + 1, 3).index_add_(0, idx[front], cc[front] * wts[front, None])
    valid = (wsum[:n_out] > 1e-6) & torch.isfinite(zbuf[:n_out])
    color = (csum[:n_out] / wsum[:n_out, None].clamp(min=1e-12)).reshape(out_h, out_w, 3)
    depth = torch.where(valid, zbuf[:n_out], torch.zeros_like(wsum[:n_out])).reshape(out_h, out_w)
    valid = valid.reshape(out_h, out_w)
    if not bool(valid.all()):
        # parallax direction: how a near point moves against a far one at the centre of the frame
        qx, qy, _ = project(torch.zeros(2), torch.zeros(2), torch.tensor([1.0, max(float(far), 1.05)]))
        horizontal = abs(float(qx[0] - qx[1])) >= abs(float(qy[0] - qy[1]))
        for axis in ((1, 0) if horizontal else (0, 1)):
            if axis == 1:
                _fill_line(color, depth, valid)
            else:
                ct, dt, vt = color.transpose(0, 1).contiguous(), depth.t().contiguous(), valid.t().contiguous()
                _fill_line(ct, dt, vt)
                color, depth, valid = ct.transpose(0, 1).contiguous(), dt.t().contiguous(), vt.t().contiguous()
        if not bool(valid.all()):
            color[~valid] = img.reshape(-1, 3).mean(0)
    return color.clamp(0.0, 1.0)
