# SPDX-License-Identifier: Apache-2.0
# Adapted from latrixlabs/obs-splat (Apache-2.0); see SOURCE.md.
"""Per-pixel trajectories and splat weights, from `obssplat/models/motion/` (bspline.py, trajectory.py, trajectory_head.py),
`obssplat/models/visibility.py`, `obssplat/models/flow/consistency.py` and `obssplat/models/payload.py`.

Displacement of a source pixel in LR px: d(u, tau) = tau·f(u) + s(tau), s the cubic B-spline residual with K uniform knots
(s(0) = 0). Splat weight: w(u, tau) = sigmoid(v(u, tau)) · exp(clamp(z(u), -8, 8)) · c(u): a visibility logit spline, a time-independent
importance and the flow consistency c = 1/2 / (1 + alpha·e) + 1/2 / (1 + beta·var). All geometry is FP32 outside autocast; splines are
elementwise multiply-adds over K, never a (TF32-prone) matmul.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import torch
import torch.nn.functional as F
from torch import nn


def cubic_bspline(x: torch.Tensor) -> torch.Tensor:
    ax = x.abs()
    inner = 2.0 / 3.0 - ax**2 + 0.5 * ax**3
    outer = (2.0 - ax).clamp(min=0) ** 3 / 6.0
    return torch.where(ax < 1, inner, outer)


def uniform_knots(num_knots: int, dtype: torch.dtype = torch.float64, device=None) -> tuple[torch.Tensor, float]:
    if num_knots < 4:
        raise ValueError(f"a cubic B-spline needs at least 4 knots, got {num_knots}")
    h = 1.0 / (num_knots - 3)
    return (torch.arange(num_knots, dtype=dtype, device=device) - 1.0) * h, h


class ResidualBSpline(nn.Module):
    """Coefficients `[..., K]` -> the residual s(tau); `knots="learned"` has a centre and a scale per basis."""

    def __init__(self, num_knots: int = 16, knots: str = "uniform"):
        super().__init__()
        if knots not in ("uniform", "learned"):
            raise ValueError(f"knots must be 'uniform' or 'learned', got {knots!r}")
        self.num_knots = num_knots
        self.learned = knots == "learned"
        if self.learned:
            centres, h = uniform_knots(num_knots, torch.float32)
            self.centres = nn.Parameter(centres)
            self.scales = nn.Parameter(torch.full((num_knots,), 1.0 / h))

    def rho_basis(self, tau: torch.Tensor) -> torch.Tensor:
        """`[T, K]` in the dtype of `tau`."""
        if self.learned:
            centres, scales = self.centres.to(tau.dtype), self.scales.to(tau.dtype)
        else:
            centres, h = uniform_knots(self.num_knots, tau.dtype, tau.device)
            scales = 1.0 / h
        return cubic_bspline(scales * (tau[:, None] - centres))

    def basis(self, tau: torch.Tensor) -> torch.Tensor:
        return self.rho_basis(tau) - self.rho_basis(torch.zeros_like(tau[:1]))

    def per_sample(self, coeffs: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """`coeffs [N, ..., K]` with one tau per sample `[N]` -> `[N, ...]`."""
        basis = self.basis(tau.to(coeffs.dtype))
        shape = (len(tau), *([1] * (coeffs.ndim - 2)))
        out = coeffs.new_zeros(coeffs.shape[:-1])
        for k in range(self.num_knots):
            out = out + basis[:, k].view(shape) * coeffs[..., k]
        return out


@dataclass
class Trajectory:
    flow: torch.Tensor  # [B, 2, H, W] (x, y), LR px
    coeffs: torch.Tensor  # [B, 2, H, W, K]
    flow_back: torch.Tensor | None = None

    def maps(self) -> dict[str, torch.Tensor]:
        return {f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) is not None}


def select_trajectory(traj: Trajectory, index: torch.Tensor) -> Trajectory:
    return replace(traj, **{k: v.index_select(0, index) for k, v in traj.maps().items()})


def displacement_at(traj: Trajectory, tau: torch.Tensor, spline: ResidualBSpline) -> torch.Tensor:
    """`[N, 2, H, W]`: the linear base tau·f plus the spline residual, one tau per sample."""
    with torch.autocast(traj.flow.device.type, enabled=False):
        t = tau.to(traj.flow.dtype).view(-1, 1, 1, 1)
        return t * traj.flow + spline.per_sample(traj.coeffs, tau)


def sample(field: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Bilinear sample of `field [B, C, H, W]` at LR coordinates `coords [B, 2, H, W]` (x, y); border value outside."""
    height, width = field.shape[2:4]
    with torch.autocast(field.device.type, enabled=False):
        grid = torch.stack([2 * coords[:, 0] / (width - 1) - 1, 2 * coords[:, 1] / (height - 1) - 1], dim=-1)
        return F.grid_sample(field, grid.to(field.dtype), mode="bilinear", padding_mode="border", align_corners=True)


def pixel_grid(batch: int, height: int, width: int, dtype=torch.float32, device=None) -> torch.Tensor:
    y, x = torch.meshgrid(torch.arange(height, dtype=dtype, device=device), torch.arange(width, dtype=dtype, device=device), indexing="ij")
    return torch.stack([x, y]).expand(batch, 2, height, width)


def fb_error(flow: torch.Tensor, flow_back: torch.Tensor) -> torch.Tensor:
    """`[B, 1, H, W]`: |flow(u) + flow_back(u + flow(u))|."""
    with torch.autocast(flow.device.type, enabled=False):
        flow, flow_back = flow.float(), flow_back.float()
        batch, _, height, width = flow.shape
        landing = pixel_grid(batch, height, width, flow.dtype, flow.device) + flow
        d = flow + sample(flow_back, landing)
        return (d[:, 0:1] * d[:, 0:1] + d[:, 1:2] * d[:, 1:2]).sqrt()


def local_variance(flow: torch.Tensor, kernel: int = 3) -> torch.Tensor:
    """`[B, 1, H, W]`: the flow variance in a k x k window, summed over x and y."""
    with torch.autocast(flow.device.type, enabled=False):
        flow = flow.float()
        pad = kernel // 2
        padded = F.pad(flow, (pad, pad, pad, pad), mode="replicate")
        mean = F.avg_pool2d(padded, kernel, stride=1)
        mean_sq = F.avg_pool2d(padded**2, kernel, stride=1)
        return (mean_sq - mean**2).clamp(min=0).sum(1, keepdim=True)


@dataclass
class MotionInputs:
    feat: torch.Tensor  # [N, C, H, W]
    aligned: torch.Tensor  # [N, C, H, W]
    flow: torch.Tensor  # [N, 2, H, W] towards the next frame of this direction
    flow_other: torch.Tensor  # towards the previous frame
    flow_next: torch.Tensor  # the next frame's flow at the landing point
    err: torch.Tensor  # [N, 1, H, W]
    var: torch.Tensor  # [N, 1, H, W]


def direction_inputs(feats: torch.Tensor, fwd: torch.Tensor, bwd: torch.Tensor) -> MotionInputs:
    """Forward-direction inputs for every frame of `feats [B, T, C, H, W]` (missing neighbours at the clip's ends are zero)."""
    b, t, _, h, w = feats.shape
    with torch.autocast(feats.device.type, enabled=False):
        fwd, bwd = fwd.float(), bwd.float()
        zero = fwd.new_zeros(b, 1, 2, h, w)
        flow = torch.cat([fwd, zero], 1).flatten(0, 1)
        flow_other = torch.cat([zero, bwd], 1).flatten(0, 1)
        next_flow = torch.cat([fwd[:, 1:], zero, zero], 1).flatten(0, 1)
        next_back = torch.cat([bwd, zero], 1).flatten(0, 1)
        landing = pixel_grid(b * t, h, w, flow.dtype, flow.device) + flow
        flow_next = sample(next_flow, landing)
        err = fb_error(flow, next_back)
        var = local_variance(flow)
        next_feat = torch.cat([feats[:, 1:], feats[:, -1:]], 1).flatten(0, 1)
        aligned = sample(next_feat.float(), landing).to(feats.dtype)
    return MotionInputs(feats.flatten(0, 1), aligned, flow, flow_other, flow_next, err, var)


def backward_inputs(feats: torch.Tensor, fwd: torch.Tensor, bwd: torch.Tensor) -> MotionInputs:
    """Backward-direction inputs (towards t - 1): the forward direction of the time-reversed clip, in the original frame order."""
    b, t = feats.shape[:2]
    rev = direction_inputs(feats.flip(1), bwd.flip(1), fwd.flip(1))

    def unflip(x):
        return x.unflatten(0, (b, t)).flip(1).flatten(0, 1)

    return MotionInputs(*(unflip(getattr(rev, f.name)) for f in fields(MotionInputs)))


class MotionHead(nn.Module):
    """Trajectory and visibility parameters per source frame and direction (one network serves both directions)."""

    def __init__(self, feat_ch=64, width=64, depth=4, num_knots=16, vis_knots=4, flow_scale=1 / 16):
        super().__init__()
        self.num_knots, self.vis_knots, self.flow_scale = num_knots, vis_knots, flow_scale
        layers: list[nn.Module] = [nn.Conv2d(2 * feat_ch + 8, width, 3, padding=1), nn.LeakyReLU(0.1)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(width, width, 3, padding=1), nn.LeakyReLU(0.1)]
        self.trunk = nn.Sequential(*layers)
        self.coeff = nn.Conv2d(width, 2 * num_knots, 3, padding=1)
        self.vis = nn.Conv2d(width, vis_knots + 1, 3, padding=1)

    def forward(self, inp: MotionInputs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """-> coefficients `[N, 2, H, W, K]`, visibility logit coefficients `[N, H, W, K_v]`, importance `[N, H, W]` (FP32)."""
        dtype = inp.feat.dtype
        flows = [f * self.flow_scale for f in (inp.flow, inp.flow_other, inp.flow_next)]
        stats = [torch.log1p(inp.err), torch.log1p(inp.var)]
        h = self.trunk(torch.cat([inp.feat, inp.aligned.to(dtype), *(t.to(dtype) for t in flows + stats)], dim=1))
        n, _, height, width = h.shape
        coeffs = self.coeff(h).float().view(n, 2, self.num_knots, height, width).permute(0, 1, 3, 4, 2)
        vis = self.vis(h).float()
        return coeffs, vis[:, :self.vis_knots].permute(0, 2, 3, 1), vis[:, self.vis_knots]


class Visibility(nn.Module):
    def __init__(self, num_knots: int = 4, clamp: float = 8.0, mode: str = "decoupled"):
        super().__init__()
        if mode not in ("decoupled", "rms"):
            raise ValueError(f"visibility mode {mode!r}")
        self.mode = mode
        self.spline = ResidualBSpline(num_knots)
        self.clamp = clamp
        self.log_alpha = nn.Parameter(torch.tensor(0.0))
        self.log_beta = nn.Parameter(torch.tensor(0.0))

    @property
    def num_knots(self) -> int:
        return self.spline.num_knots

    def consistency(self, err: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
        with torch.autocast(err.device.type, enabled=False):
            alpha, beta = self.log_alpha.exp(), self.log_beta.exp()
            return 0.5 / (1 + alpha * err.float()) + 0.5 / (1 + beta * var.float())

    def at(self, coeffs: torch.Tensor, z: torch.Tensor, c: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """Weights `[N, ...]` with one tau per sample."""
        with torch.autocast(coeffs.device.type, enabled=False):
            coeffs = coeffs.float()
            basis = self.spline.rho_basis(tau.to(coeffs.device, torch.float32))
            shape = (len(tau), *([1] * (coeffs.ndim - 2)))
            logit = coeffs.new_zeros(coeffs.shape[:-1])
            for k in range(self.num_knots):
                logit = logit + basis[:, k].view(shape) * coeffs[..., k]
            if self.mode == "rms":
                return torch.sigmoid(logit)
            importance = torch.exp(z.float().clamp(-self.clamp, self.clamp))
            return torch.sigmoid(logit) * importance * c.float()


class PayloadHead(nn.Module):
    """What a source point carries into the splat: a learned payload and the raw LR RGB."""

    def __init__(self, feat_ch: int = 64, payload_ch: int = 16):
        super().__init__()
        self.payload_ch = payload_ch
        self.payload = nn.Sequential(nn.Conv2d(feat_ch, feat_ch, 3, padding=1), nn.LeakyReLU(0.1), nn.Conv2d(feat_ch, payload_ch, 1))

    @property
    def channels(self) -> int:
        return self.payload_ch + 3

    def forward(self, feats: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.payload(feats), rgb.to(feats.dtype)], dim=1)

