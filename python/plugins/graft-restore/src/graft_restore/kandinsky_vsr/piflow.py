"""The pi-Flow DX sampler of the distilled Kandinsky 6 checkpoints: the model is evaluated nfe times; each evaluation gives
n_grid predictions of the clean latent over its segment of raw time, and a network-free policy that interpolates them is
integrated in up to 128 Euler substeps per unit of raw time to the next grid point. Float32 throughout.

After diffusers' scheduling_piflow.py (Apache-2.0, after Lakonik/LakonLab); see SOURCE.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from graft_restore.kandinsky_vsr.config import PiflowConfig


def shift_time(t: torch.Tensor, shift: float) -> torch.Tensor:
    """Raw flow time -> the shifted sigma the model sees."""
    return shift * t / (1 + (shift - 1) * t)


@dataclass
class Schedule:
    raw: list[torch.Tensor]  # raw time at each evaluation (float32 scalars)
    segments: list[float]
    sigmas: list[torch.Tensor]  # shifted

    def timestep(self, i: int, train_steps: int) -> torch.Tensor:
        return self.sigmas[i] * train_steps


def schedule(cfg: PiflowConfig, steps: int | None = None) -> Schedule:
    """The distilled schedule of steps evaluations (the bundle's nfe by default): equal segments of raw time, the last one
    final_step as long; walked one segment at a time as the release does (the last bits differ from 1 - i x segment)."""
    n = int(steps or cfg.nfe)
    seg = 1.0 / (n - (1.0 - cfg.final_step))
    segments = [seg] * (n - 1) + [seg * cfg.final_step]
    raw_t = torch.ones((), dtype=torch.float32)
    raws = []
    for s in segments:
        raws.append(raw_t)
        raw_t = (raw_t - s).clamp(min=cfg.eps)
    return Schedule(raws, segments, [shift_time(r, cfg.shift) for r in raws])


def _interpolate(x0s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """x0s [B, n, ...] predictions on a grid over 0..1, t [B, 1, ...] -> the linear interpolation at t."""
    n = x0s.size(1)
    t = t.clamp(min=0, max=1) * (n - 1)
    t0 = t.floor().to(torch.long).clamp(min=0, max=n - 2)
    t1 = t0 + 1
    values = torch.gather(x0s, dim=1, index=torch.stack([t0, t1], dim=1).expand(-1, -1, *x0s.shape[2:]))
    return (t1 - t) * values[:, 0] + (t - t0) * values[:, 1]


def step(cfg: PiflowConfig, sched: Schedule, i: int, output: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
    """One evaluation's update: output [..., n_grid x C] of the model at sample [..., C] (batch first) -> the sample at the
    next grid point, in the sample's dtype."""
    dtype = sample.dtype
    x = sample.float()
    if output.shape[:-1] != x.shape[:-1] or output.shape[-1] != cfg.n_grid * x.shape[-1]:
        raise ValueError(f"the model gave {tuple(output.shape)} for a sample of {tuple(x.shape)} and {cfg.n_grid} grid points")
    grid = output.reshape(*output.shape[:-1], cfg.n_grid, x.shape[-1]).movedim(-2, 1)
    b, ndim = x.shape[0], x.dim()
    shape = (b, *((ndim - 1) * [1]))
    shift, eps = cfg.shift, cfg.eps
    raw_src = sched.raw[i].to(x.device)
    sigma_src = sched.sigmas[i].to(x.device).expand(b).reshape(shape)
    segment = torch.full((b,), sched.segments[i], device=x.device, dtype=torch.float32).reshape(shape)
    # The policy over this segment (it sees the nominal segment, so the last one ends at 0; only the rollout stops at eps).
    raw_t_src = sigma_src / (shift + (1 - shift) * sigma_src)
    raw_t_dst = (raw_t_src - segment).clamp(min=0)
    size = (raw_t_src - raw_t_dst).clamp(min=eps)
    x0s = x.unsqueeze(1) - sigma_src.unsqueeze(1) * grid

    def velocity(xt: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        raw = sigma / (shift + (1 - shift) * sigma)
        return (xt - _interpolate(x0s, (raw - raw_t_dst) / size)) / sigma.clamp(min=eps)

    start = raw_src.expand(b).reshape(shape)
    end = (raw_src - sched.segments[i]).clamp(min=eps).expand(b).reshape(shape)
    delta = start - end
    n = (delta * cfg.substeps).round().to(torch.long).clamp(min=1)
    sub = delta / n
    raw_t, sigma = start, sigma_src
    for k in range(int(n.max().item())):
        v = velocity(x, sigma)
        raw_next = (raw_t - sub).clamp(min=0)
        sigma_next = shift_time(raw_next, shift)
        active = n > k
        x = torch.where(active, x + v * (sigma_next - sigma), x)
        sigma = torch.where(active, sigma_next, sigma)
        raw_t = torch.where(active, raw_next, raw_t)
    return x.to(dtype)
