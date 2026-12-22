# SPDX-License-Identifier: Apache-2.0
# Adapted from latrixlabs/obs-splat (Apache-2.0); see SOURCE.md.
"""RAFT optical flow for whole clips (ObsSplat's flow network, from `obssplat/models/flow/raft.py`).

torchvision's RAFT-large architecture; its trained weights are part of the ObsSplat file (`flow.raft.*`).

- Frames in [0, 1] go to RAFT's [-1, 1] and are padded (replicate, bottom / right) to a multiple of 8 and at least 128 px (the
  correlation pyramid needs 16 px feature maps); flows are cropped back. Flows are in LR pixels, (x, y).
- Every frame is encoded once; both directions of the consecutive pairs of a chunk are refined together (their base correlation
  matrices are transposes). Only the final iteration is upsampled (torchvision upsamples every one; the result is the same).
- The correlation volume, its lookup, the coordinates and the upsampling are FP32 outside autocast. On a GPU the feature and context
  encoders, the update block and the mask head run in BF16 autocast, as the release runs them; on the CPU everything is FP32.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.optical_flow import raft as tv_raft

MIN_SIZE = 128  # 8 x 2^levels with RAFT's 4-level correlation pyramid
MAX_LOOKUP_BATCH = 65535  # cuDNN grid sampler limit on the correlation lookup batch


def _coords_grid(batch: int, height: int, width: int, device: torch.device) -> torch.Tensor:
    y, x = torch.meshgrid(torch.arange(height, device=device, dtype=torch.float32),
                          torch.arange(width, device=device, dtype=torch.float32), indexing="ij")
    return torch.stack([x, y]).expand(batch, 2, height, width)


def _pyramid(base: torch.Tensor, levels: int) -> list[torch.Tensor]:
    if min(base.shape[-2:]) < 2**levels:
        raise ValueError("feature grid too small for the correlation pyramid")
    result = [base]
    for _ in range(1, levels):
        result.append(F.avg_pool2d(result[-1], 2, 2))
    return result


def _lookup(coords: torch.Tensor, pyramid: list[torch.Tensor], radius: int) -> torch.Tensor:
    side = 2 * radius + 1
    d = torch.linspace(-radius, radius, side, device=coords.device)
    delta = torch.stack(torch.meshgrid(d, d, indexing="ij"), dim=-1).view(1, side, side, 2)
    batch, _, height, width = coords.shape
    centroids = coords.permute(0, 2, 3, 1).reshape(batch * height * width, 1, 1, 2)
    indexed = []
    for volume in pyramid:
        sampled = tv_raft.grid_sample(volume, centroids + delta, align_corners=True, mode="bilinear")
        indexed.append(sampled.view(batch, height, width, -1))
        centroids = centroids / 2
    return torch.cat(indexed, dim=-1).permute(0, 3, 1, 2).contiguous()


@dataclass
class ClipFlows:
    """Flows between consecutive frames of clips `[B, T, 3, H, W]` (LR px, (x, y)).

    `fwd[:, i]`: frame i -> i+1, defined on frame i; `bwd[:, i]`: frame i+1 -> i, defined on frame i+1."""

    fwd: torch.Tensor  # [B, T-1, 2, H, W]
    bwd: torch.Tensor  # [B, T-1, 2, H, W]


class RAFTFlow(nn.Module):
    """Bidirectional RAFT-large flows for all consecutive pairs of a clip."""

    def __init__(self, iters: int = 12):
        super().__init__()
        self.raft = tv_raft.raft_large(weights=None, progress=False)
        self.iters = iters

    def _refine(self, context_out: torch.Tensor, pyramid: list[torch.Tensor], bf16: bool) -> torch.Tensor:
        raft = self.raft
        batch, _, height, width = context_out.shape
        amp = torch.autocast(context_out.device.type, dtype=torch.bfloat16, enabled=bf16)
        context_out = context_out.float()
        hidden_size = raft.update_block.hidden_state_size
        hidden, context = torch.split(context_out, [hidden_size, context_out.shape[1] - hidden_size], dim=1)
        hidden, context = torch.tanh(hidden), F.relu(context)
        coords0 = _coords_grid(batch, height, width, context_out.device)
        coords1 = coords0.clone()
        for _ in range(self.iters):
            corr = _lookup(coords1, pyramid, raft.corr_block.radius)
            with amp:
                hidden, delta = raft.update_block(hidden, context, corr, coords1 - coords0)
            coords1 = coords1 + delta.float()
        with amp:
            up_mask = raft.mask_predictor(hidden)
        return tv_raft.upsample_flow(flow=coords1 - coords0, up_mask=up_mask.float())

    def forward(self, frames: torch.Tensor) -> ClipFlows:
        """`frames [B, T, 3, H, W]` in [0, 1] -> `ClipFlows`."""
        if frames.shape[1] < 2:
            raise ValueError("a clip needs at least two frames")
        h, w = frames.shape[-2:]
        ph, pw = max(-h % 8, MIN_SIZE - h), max(-w % 8, MIN_SIZE - w)
        pad = (0, pw, 0, ph)
        # pairs per refinement: both directions of every pair go through the grid sampler as one batch
        intervals = max(1, MAX_LOOKUP_BATCH // (((h + ph) // 8) * ((w + pw) // 8)) // 2)
        bf16 = frames.is_cuda
        raft = self.raft
        forward, backward = [], []
        with torch.autocast(frames.device.type, enabled=False):
            for clip in frames.unbind():
                f, b = [], []
                for i in range(0, len(clip) - 1, intervals):
                    images = F.pad(clip[i:i + intervals + 1].float() * 2 - 1, pad, mode="replicate")
                    with torch.autocast(frames.device.type, dtype=torch.bfloat16, enabled=bf16):
                        fmap = raft.feature_encoder(images)
                        ctx = raft.context_encoder(images)
                    _, c, hh, ww = fmap.shape
                    feats = fmap.float().flatten(2)
                    corr = torch.bmm(feats[:-1].transpose(1, 2), feats[1:]) / c**0.5
                    level = torch.cat((corr, corr.transpose(1, 2))).reshape(-1, 1, hh, ww)
                    del corr
                    pyramid = _pyramid(level, raft.corr_block.num_levels)
                    del level
                    flow = self._refine(torch.cat((ctx[:-1], ctx[1:])), pyramid, bf16)
                    ff, bb = flow[..., :h, :w].chunk(2)
                    f.append(ff)
                    b.append(bb)
                forward.append(torch.cat(f))
                backward.append(torch.cat(b))
        return ClipFlows(torch.stack(forward), torch.stack(backward))
