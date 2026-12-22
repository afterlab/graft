# SPDX-License-Identifier: Apache-2.0
# Adapted from latrixlabs/obs-splat (Apache-2.0); see SOURCE.md.
"""ObsSplat end to end, from `obssplat/models/obssplat.py`, `obssplat/models/clip_model.py` and `obssplat/models/config.py`.

encode (once per streaming window): RAFT flows -> RVRT + IART features -> motion head for both directions of every frame (trajectory
coefficients, visibility logit spline, importance) -> consistency weights -> payload (+ raw RGB, + forward-backward error).
render (per output frame t + tau, batched): sources t (forward, tau) and t + 1 (backward, 1 - tau) -> normalised FP32 splat on the x4 grid
-> set fusion (+ RGB base) -> S2D decoder -> RGB base + residual -> the learned scale head above x4 (bicubic below).

Geometry, weights, splat and the RGB output are FP32 outside autocast; on a GPU the heads, encoder, fusion and decoder run in BF16 autocast.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass, fields

import torch
import torch.nn.functional as F
from torch import nn

from graft_restore.obssplat import splat
from graft_restore.obssplat.decoder import S2DDecoder
from graft_restore.obssplat.fusion import SetFusion
from graft_restore.obssplat.raft import ClipFlows, RAFTFlow
from graft_restore.obssplat.rvrt import RVRTEncoder, encoder_config
from graft_restore.obssplat.scale_head import ScaleHead
from graft_restore.obssplat.trajectory import (MotionHead, MotionInputs, PayloadHead, ResidualBSpline, Trajectory, Visibility,
                                               backward_inputs, direction_inputs, displacement_at, pixel_grid, select_trajectory)

CORE_SCALE = 4
EXPOSURE_COND_CHANNELS = {"none": 0, "global": 2}


@dataclass(frozen=True)
class ObsSplatConfig:
    """The release's model configuration (the field names of its `model_config` metadata); values this port does not implement are
    refused by `check`, as the release refuses them."""

    raft: str = "large"
    raft_iters: int = 12
    raft_scale: int = 1
    encoder: str = "rvrt128_iart"
    feat_ch: int = 64
    base: str = "linear"
    num_knots: int = 16
    knots: str = "uniform"
    vis_knots: int = 4
    motion_width: int = 64
    motion_depth: int = 4
    refine_iters: int = 0
    consistency_weight: bool = True
    visibility: str = "decoupled"
    sources: int = 2
    payload_ch: int = 16
    context_ch: int = 0
    fusion: str = "set"
    fusion_embed: int = 64
    fusion_coverage: bool = True
    rgb_base: bool = True
    decoder_width: int = 192
    decoder_blocks: int = 6
    decoder_attn_blocks: int = 0
    keyframe_projection: bool = False
    projection_delta: float = 1.0 / 255
    backproj_iters: int = 0
    scale_head: str = "learned"
    hr_feedback: bool = False
    exposure_cond: str = "global"
    degrade_cond: bool = False
    preclean_blocks: int = 0
    preclean_ch: int = 64
    render_chunk: int = 8

    def check(self) -> None:
        supported = {
            "raft": ("large",), "raft_scale": (1,), "encoder": ("rvrt128_iart",), "base": ("linear",), "knots": ("uniform", "learned"),
            "refine_iters": (0,), "visibility": ("decoupled", "rms"), "sources": (2,), "context_ch": (0,), "fusion": ("set",),
            "decoder_attn_blocks": (0,), "keyframe_projection": (False,), "backproj_iters": (0,), "scale_head": ("learned", "bicubic"),
            "hr_feedback": (False,), "exposure_cond": tuple(EXPOSURE_COND_CHANNELS), "degrade_cond": (False,), "preclean_blocks": (0,),
        }
        bad = {k: getattr(self, k) for k, allowed in supported.items() if getattr(self, k) not in allowed}
        if bad:
            raise ValueError(f"model options this version of ObsSplat does not implement: {bad}")
        if self.raft_iters < 1 or self.render_chunk < 1:
            raise ValueError(f"raft_iters {self.raft_iters} / render_chunk {self.render_chunk}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> ObsSplatConfig:
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"unknown model config fields: {unknown}")
        return cls(**values)


@dataclass
class Direction:
    """Per-frame trajectory and weights of one direction, frames flattened to B·T."""

    traj: Trajectory
    vis: torch.Tensor  # [BT, H, W, K_v]
    z: torch.Tensor  # [BT, H, W]
    c: torch.Tensor  # [BT, H, W]
    err: torch.Tensor  # [BT, 1, H, W]


@dataclass
class ClipState:
    frames: torch.Tensor  # [B, T, 3, H, W]
    flows: ClipFlows
    feats: torch.Tensor  # [B, T, C, H, W]
    fwd: Direction
    bwd: Direction
    payload: torch.Tensor  # [BT, C_p + 3, H, W]
    exposure: torch.Tensor | None = None  # [B, T, 2]


def flat_targets(batch: int, interval: torch.Tensor, tau: torch.Tensor, device: torch.device):
    """Targets shared by the batch (`[M]`) or per clip (`[B, M]`) -> (clip index, interval, tau), each `[B·M]` clip-major."""
    interval, tau = interval.to(device), tau.to(device).float()
    if interval.shape != tau.shape or interval.ndim not in (1, 2):
        raise ValueError(f"interval {tuple(interval.shape)} and tau {tuple(tau.shape)}: expected [M] or [B, M]")
    m = interval.shape[-1]
    clip = torch.arange(batch, device=device).repeat_interleave(m)
    if interval.ndim == 1:
        return clip, interval.repeat(batch), tau.repeat(batch)
    return clip, interval.flatten(), tau.flatten()


class ObsSplat(nn.Module):
    encode_window = 20  # input frames encoded together (16 owned and a (2, 2) halo)
    halo = (2, 2)

    def __init__(self, cfg: ObsSplatConfig):
        super().__init__()
        cfg.check()
        self.cfg = cfg
        self.flow = RAFTFlow(cfg.raft_iters)
        self.encoder = RVRTEncoder(encoder_config(cfg.feat_ch), EXPOSURE_COND_CHANNELS[cfg.exposure_cond])
        self.motion = MotionHead(cfg.feat_ch, cfg.motion_width, cfg.motion_depth, cfg.num_knots, cfg.vis_knots)
        self.spline = ResidualBSpline(cfg.num_knots, cfg.knots)
        self.visibility = Visibility(cfg.vis_knots, mode=cfg.visibility)
        self.payload = PayloadHead(cfg.feat_ch, cfg.payload_ch)
        map_ch = self.payload.channels + 1  # payload, RGB, consistency error
        self.fusion = SetFusion(map_ch, cfg.fusion_embed, rgb_slice=slice(cfg.payload_ch, cfg.payload_ch + 3), coverage=cfg.fusion_coverage)
        self.decoder = S2DDecoder(self.fusion.out_channels, cfg.decoder_width, cfg.decoder_blocks,
                                  exposure_dim=4 if self.uses_exposure else 0)
        self.scale_head = ScaleHead(cfg.decoder_width) if cfg.scale_head == "learned" else None

    def train(self, mode: bool = True):
        super().train(mode)
        self.flow.eval()  # RAFT's context encoder has frozen batch norms
        return self

    @property
    def uses_exposure(self) -> bool:
        return self.cfg.exposure_cond != "none"

    def autocast(self, device: torch.device):
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")

    # ------------------------------------------------------------------ encode
    def _exposure_inputs(self, frames: torch.Tensor, exposure: torch.Tensor | None) -> torch.Tensor | None:
        """(e, known) per input frame `[B, T, 2]` (zeros: unknown), or None for a model without exposure conditioning."""
        if not self.uses_exposure:
            return None
        b, t = frames.shape[:2]
        if exposure is None:
            return frames.new_zeros(b, t, 2)
        exposure = exposure[..., :2]
        if exposure.shape != (b, t, 2):
            raise ValueError(f"exposure {tuple(exposure.shape)}, expected {(b, t, 2)}")
        return exposure

    def _direction(self, inp: MotionInputs, coeffs, vis, z) -> Direction:
        c = self.visibility.consistency(inp.err[:, 0], inp.var[:, 0])
        if not self.cfg.consistency_weight:
            c = torch.ones_like(c)
        return Direction(Trajectory(flow=inp.flow, coeffs=coeffs, flow_back=inp.flow_other), vis, z, c, inp.err)

    def encode(self, frames: torch.Tensor, flows: ClipFlows | None = None, exposure: torch.Tensor | None = None) -> ClipState:
        """`frames [B, T, 3, H, W]` in [0, 1]; `exposure [B, T, 2]` (e, known) per frame, None: unknown."""
        b, t = frames.shape[:2]
        if flows is None:
            flows = self.flow(frames)
        exposure = self._exposure_inputs(frames, exposure)
        cond = None if exposure is None else exposure.float()[..., None, None].expand(b, t, 2, *frames.shape[-2:])
        feats = self.encoder(frames, flows, cond)
        inp_f = direction_inputs(feats, flows.fwd, flows.bwd)
        inp_b = backward_inputs(feats, flows.fwd, flows.bwd)
        both = MotionInputs(*(torch.cat([getattr(inp_f, f.name), getattr(inp_b, f.name)]) for f in fields(MotionInputs)))
        coeffs, vis, z = self.motion(both)
        del both
        n = b * t
        fwd = self._direction(inp_f, coeffs[:n], vis[:n], z[:n])
        bwd = self._direction(inp_b, coeffs[n:], vis[n:], z[n:])
        payload = self.payload(feats.flatten(0, 1), frames.flatten(0, 1))
        return ClipState(frames, flows, feats, fwd, bwd, payload, exposure)

    # ------------------------------------------------------------------ render
    def _sources(self, state: ClipState, interval: torch.Tensor, tau: torch.Tensor):
        """Per source: (frame index into B·T, displacement `[BM, 2, H, W]`, weight `[BM, H, W]`, |dt|, direction)."""
        b, t = state.frames.shape[:2]
        clip, t_m, tau_m = flat_targets(b, interval, tau, state.frames.device)

        def idx(offset):
            frame = t_m + offset
            valid = ((frame >= 0) & (frame < t)).float()
            return clip * t + frame.clamp(0, t - 1), valid

        def weight(d: Direction, index, s):
            return self.visibility.at(d.vis.index_select(0, index), d.z.index_select(0, index), d.c.index_select(0, index), s)

        def disp(d: Direction, index, s):
            return displacement_at(select_trajectory(d.traj, index), s, self.spline)

        i0, v0 = idx(0)  # frame t, forward, tau
        i1, v1 = idx(1)  # frame t + 1, backward, 1 - tau
        s1 = 1 - tau_m
        return tau_m, [(i0, disp(state.fwd, i0, tau_m), weight(state.fwd, i0, tau_m) * v0[:, None, None], tau_m, state.fwd),
                       (i1, disp(state.bwd, i1, s1), weight(state.bwd, i1, s1) * v1[:, None, None], s1, state.bwd)]

    def renders_scale(self, scale: int) -> bool:
        return self.scale_head is not None and scale > CORE_SCALE

    def render(self, state: ClipState, interval: torch.Tensor, tau: torch.Tensor, scale: int = CORE_SCALE) -> torch.Tensor:
        """Targets (`interval`, `tau` `[M]` or `[B, M]`) -> `[B·M, 3, s·H, s·W]` FP32, clip-major. Above x4 the learned scale head refines
        the bicubic resize of the x4 frame; below it the x4 frame is resized (bicubic, antialiased)."""
        h, w = state.frames.shape[-2:]
        device = state.frames.device
        tau_m, sources = self._sources(state, interval, tau)
        bm = len(sources[0][0])
        grid = pixel_grid(bm, h, w, torch.float32, device)
        with torch.autocast(device.type, enabled=False):
            pos, weights, payloads, dts = [], [], [], []
            for index, disp, wgt, dt, d in sources:
                pos.append(splat.lr_to_hr(grid + disp.float()).flatten(2).transpose(1, 2))
                weights.append(wgt.flatten(1))
                payloads.append(torch.cat([state.payload.index_select(0, index).float(), d.err.index_select(0, index)], 1))
                dts.append(dt)
            payload = torch.stack(payloads, 1).flatten(0, 1).flatten(2).transpose(1, 2)  # [BM·N, HW, C_x]
            pos = torch.stack(pos, 1).flatten(0, 1)
            weights = torch.stack(weights, 1).flatten(0, 1)
            dt = torch.stack(dts, 1)
            maps, log_coverage = splat.splat(payload, pos, weights, (h * CORE_SCALE, w * CORE_SCALE))
            del payload, pos, weights
        tokens, base = self.fusion(maps.unflatten(0, dt.shape), log_coverage.unflatten(0, dt.shape), dt)
        del maps, log_coverage
        learned = self.renders_scale(scale)
        exposure = None
        if self.uses_exposure:  # (e, known) of the target's keyframes t and t + 1
            flat = state.exposure.flatten(0, 1)
            exposure = torch.cat([flat.index_select(0, sources[0][0])[:, :2], flat.index_select(0, sources[1][0])[:, :2]], 1)
        x = self.decoder(tokens, tau_m, return_features=learned, exposure=exposure)
        if learned:
            x, features = x
        if self.cfg.rgb_base:
            x = base + x
        if scale != CORE_SCALE:
            size = (h * scale, w * scale)
            if learned:
                with torch.autocast(device.type, enabled=False):
                    return self.scale_head(features.float(), x, size)
            return F.interpolate(x, size=size, mode="bicubic", antialias=scale < CORE_SCALE)
        return x

    # ------------------------------------------------------------------ clips
    def windows(self, num_in: int) -> list[tuple[int, int, int, int]]:
        """Streaming windows `(start, stop, owned_start, owned_stop)` in input frames: `encode_window` frames are encoded, the owned frames'
        intervals are rendered from that state, every frame an owned interval reads (`halo` around it) lies inside the window."""
        win = self.encode_window
        left, right = self.halo
        owned = win - left - right
        if num_in <= win:
            return [(0, num_in, 0, num_in)]
        out, s = [], 0
        while s < num_in:
            e = min(s + owned, num_in)
            w0 = max(0, min(s - left, num_in - win))
            w1 = min(num_in, max(e + right, w0 + win))
            out.append((w0, w1, s, e))
            s = e
        return out

    def render_batch(self, height: int, width: int, scale: int, count: int, budget: int | None) -> int:
        """Targets rendered together: bounded by the working set of the PyTorch splat and fusion (~4 KiB per core-grid pixel) and the
        scale head (~2 KiB per output pixel); the tail balanced without adding batches."""
        if budget is None:
            return self.cfg.render_chunk
        per_token = CORE_SCALE**2 * 4096
        if self.renders_scale(scale):
            per_token = max(per_token, scale**2 * 2048)
        limit = min(64, max(1, budget // (height * width * per_token)))
        batches = max(1, -(-count // limit))
        return max(1, -(-count // batches))

    @torch.no_grad()
    def video(self, frames: torch.Tensor, scale: int, time_scale: int, exposure: torch.Tensor | None = None,
              budget: int | None = None, on_window=None) -> Iterator[torch.Tensor]:
        """`frames [T, 3, h, w]` in [0, 1] -> float RGB chunks `[n, 3, s·h, s·w]` in output order: (T - 1)·r + 1 frames, frame n at
        interval n // r and tau (n mod r) / r. `exposure [T, 2]` or None (unknown). `on_window()` runs before each window's encode."""
        num_in, _, h, w = frames.shape
        total = (num_in - 1) * time_scale + 1
        with self.autocast(frames.device):
            for w0, w1, own0, own1 in self.windows(num_in):
                if on_window is not None:
                    on_window()
                n = torch.arange(own0 * time_scale, min(own1 * time_scale, total), device=frames.device)
                interval = n // time_scale - w0
                tau = (n % time_scale).float() / time_scale
                window = None if exposure is None else exposure[w0:w1].unsqueeze(0)
                state = self.encode(frames[w0:w1].unsqueeze(0), exposure=window)
                chunk = self.render_batch(h, w, scale, len(tau), budget)
                for start in range(0, len(tau), chunk):
                    yield self.render(state, interval[start:start + chunk], tau[start:start + chunk], scale=scale).float()
                del state
