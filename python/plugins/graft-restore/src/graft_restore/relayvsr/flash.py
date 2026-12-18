"""The RelayVSR decoder ("Flash"): a small streaming network that reconstructs every frame.

Ported from kopperx/RelayVSR `refvsr_inference/models/flash/{model,_flashvsr_ops,_local_attention}.py` (Apache-2.0),
with the x2 geometry of ModelTC/LightX2V `lightx2v/models/networks/relayvsr` (Apache-2.0: third encoder conv at
stride 2, the same 16x pixel-shuffle head). The low-resolution frame is encoded to tokens at 1/4 (x4) or 1/8 (x2) of its
size; each of the 10 grouped-query blocks attends, in local windows (`local.py`, centred rule), to the two reference
latents of its window (their keys and values primed once through the blocks with their own projections), the previous
frame and the current one, with a 3-D RoPE in which the references sit at time 0 and video frames at their offset from
the current frame. The output is a bicubic upscale of the frame plus a pixel-shuffled residual.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_restore.relayvsr.config import FlashConfig
from graft_restore.relayvsr.local import local_attention

ROPE_DIMS = (16, 24, 24)  # temporal, height, width channels of a 64-channel head


class LREncoder(nn.Module):
    def __init__(self, cfg: FlashConfig):
        super().__init__()
        c0, c1, c2 = cfg.encoder
        last = cfg.downsample // 4  # 1 at x4, 2 at x2
        self.layers = nn.Sequential(nn.Conv2d(3, c0, 3, 2, 1), nn.SiLU(), nn.Conv2d(c0, c1, 3, 2, 1), nn.SiLU(),
                                    nn.Conv2d(c1, c2, 3, last, 1), nn.SiLU(), nn.Conv2d(c2, cfg.dim, 1))
        self.norm = nn.RMSNorm(cfg.dim, eps=cfg.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.layers(x).flatten(2).transpose(1, 2))


class ConditionEncoder(nn.Module):
    def __init__(self, cfg: FlashConfig):
        super().__init__()
        self.projection = nn.Conv2d(cfg.condition_channels, cfg.dim, 1)
        self.norm = nn.RMSNorm(cfg.dim, eps=cfg.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.projection(x).flatten(2).transpose(1, 2))


class Attention(nn.Module):
    def __init__(self, cfg: FlashConfig):
        super().__init__()
        kv = cfg.kv_heads * cfg.head_dim
        self.heads, self.kv_heads, self.head_dim = cfg.heads, cfg.kv_heads, cfg.head_dim
        self.query = nn.Linear(cfg.dim, cfg.dim)
        self.key = nn.Linear(cfg.dim, kv)
        self.value = nn.Linear(cfg.dim, kv)
        self.condition_key = nn.Linear(cfg.dim, kv)
        self.condition_value = nn.Linear(cfg.dim, kv)
        self.key_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.eps)
        self.value_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.eps)
        self.output = nn.Linear(cfg.dim, cfg.dim)

    def project(self, x: torch.Tensor, condition: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`[1, N, dim]` -> q `[1, heads, N, D]`, normalised unrotated k / v `[1, kv_heads, N, D]`."""
        q = self.query(x).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        k = (self.condition_key if condition else self.key)(x).unflatten(-1, (self.kv_heads, self.head_dim)).transpose(1, 2)
        v = (self.condition_value if condition else self.value)(x).unflatten(-1, (self.kv_heads, self.head_dim)).transpose(1, 2)
        return q, self.key_norm(k), self.value_norm(v)


class FeedForward(nn.Module):
    def __init__(self, cfg: FlashConfig):
        super().__init__()
        self.gate_up_proj = nn.Linear(cfg.dim, 2 * cfg.hidden, bias=False)
        self.down = nn.Linear(cfg.hidden, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, cfg: FlashConfig):
        super().__init__()
        self.attention_norm = nn.RMSNorm(cfg.dim, eps=cfg.eps)
        self.attention = Attention(cfg)
        self.feed_forward_norm = nn.RMSNorm(cfg.dim, eps=cfg.eps)
        self.feed_forward = FeedForward(cfg)

    def forward(self, x: torch.Tensor, attend: Callable, condition: bool) -> tuple[torch.Tensor, tuple]:
        """`attend(q, k, v)` -> (the attention's result, what the caller keeps of k and v)."""
        a = self.attention
        out, keep = attend(*a.project(self.attention_norm(x), condition=condition))
        x = x + a.output(out.transpose(1, 2).flatten(2))
        return x + self.feed_forward(self.feed_forward_norm(x)), keep


class Backbone(nn.Module):
    def __init__(self, cfg: FlashConfig):
        super().__init__()
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.depth))


def _inv_freq(dim: int, theta: float) -> torch.Tensor:
    return 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))


def rope(times: tuple[int, ...], h: int, w: int, theta: float, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """cos / sin `[len(times) * h * w, 32]` (one angle per channel pair), rounded to the compute dtype as the release does."""
    t = torch.tensor(times, dtype=torch.float32).view(-1, 1, 1).expand(-1, h, w)
    y = torch.arange(h, dtype=torch.float32).view(1, -1, 1).expand(len(times), -1, w)
    x = torch.arange(w, dtype=torch.float32).view(1, 1, -1).expand(len(times), h, -1)
    ang = torch.cat([p.reshape(-1, 1) * _inv_freq(d, theta) for p, d in zip((t, y, x), ROPE_DIMS, strict=True)], dim=-1)
    return ang.cos().to(device=device, dtype=dtype), ang.sin().to(device=device, dtype=dtype)


def apply_rope(x: torch.Tensor, table: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Rotate adjacent pairs of `[1, H, N, D]` in its own dtype (the release's _RotaryEmbedding3D.apply)."""
    cos, sin = table
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class RelayFlash(nn.Module):
    def __init__(self, cfg: FlashConfig):
        super().__init__()
        self.cfg = cfg
        self.lr_encoder = LREncoder(cfg)
        self.condition_encoder = ConditionEncoder(cfg)
        self.video_type_embedding = nn.Parameter(torch.zeros(1, 1, cfg.dim))
        self.condition_type_embedding = nn.Parameter(torch.zeros(1, 1, cfg.dim))
        self.backbone = Backbone(cfg)
        self.spatial_head = nn.Sequential(nn.Linear(cfg.dim, cfg.head_dim_out), nn.SiLU())
        out = 3 * cfg.shuffle * cfg.shuffle
        self.residual_projection = nn.Linear(cfg.head_dim_out, out)
        self.condition_rgb_projection = nn.Linear(cfg.head_dim_out, out)  # training-time head, kept to load the file strictly

    @torch.no_grad()
    def prime(self, latent: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """A reference latent `[1, C, h, w]` -> per block its normalised, unrotated condition keys and values."""
        cfg = self.cfg
        h, w = latent.shape[-2:]
        dt = self.video_type_embedding.dtype
        x = self.condition_encoder(latent.to(dt)) + self.condition_type_embedding
        table = rope((0,), h, w, cfg.rope_theta, x.device, x.dtype)
        caches = []

        def attend(q, k, v):
            return local_attention(apply_rope(q, table), apply_rope(k, table), v, h=h, w=w, windows=(cfg.condition_window,), mode="centered"), (k, v)

        for block in self.backbone.blocks:
            x, keep = block(x, attend, True)
            caches.append(keep)
        return caches

    @torch.no_grad()
    def decode(self, lr: torch.Tensor, start: list, end: list, history: list | None) -> tuple[torch.Tensor, list]:
        """One frame `[1, 3, H, W]` in -1..1 (H, W multiples of the token size) with the window's two primed references and
        the previous frames' keys / values (None at the window's first frame) -> (`[1, 3, sH, sW]` in -1..1, new history)."""
        cfg = self.cfg
        dt = self.video_type_embedding.dtype
        lr = lr.to(dt)
        h, w = lr.shape[-2] // cfg.downsample, lr.shape[-1] // cfg.downsample
        x = self.lr_encoder(lr) + self.video_type_embedding
        prev = 0 if history is None else history[0][0].shape[2] // (h * w)
        q_rope = rope((0,), h, w, cfg.rope_theta, x.device, x.dtype)
        k_rope = rope((0, 0, *range(-prev, 1)), h, w, cfg.rope_theta, x.device, x.dtype)
        windows = (cfg.start_window, cfg.end_window) + (cfg.video_window,) * (prev + 1)
        keep = (cfg.history - 1) * h * w
        new_history = []
        for i, block in enumerate(self.backbone.blocks):
            def attend(q, k, v, i=i):
                video_k = k if history is None else torch.cat([history[i][0], k], dim=2)
                video_v = v if history is None else torch.cat([history[i][1], v], dim=2)
                keys = apply_rope(torch.cat([start[i][0], end[i][0], video_k], dim=2), k_rope)
                values = torch.cat([start[i][1], end[i][1], video_v], dim=2)
                out = local_attention(apply_rope(q, q_rope), keys, values, h=h, w=w, windows=windows, mode="centered")
                return out, ((video_k[:, :, -keep:], video_v[:, :, -keep:]) if keep else None)

            x, kept = block(x, attend, False)
            new_history.append(kept)
        pixels = self.residual_projection(self.spatial_head(x))
        pixels = pixels.transpose(1, 2).reshape(1, -1, h, w)
        residual = F.pixel_shuffle(pixels, cfg.shuffle)
        base = F.interpolate(lr, scale_factor=cfg.scale, mode="bicubic", align_corners=False)
        return base + residual, (new_history if keep else None)
