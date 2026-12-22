"""Attention with RMS-normalised heads, a per-head output gate and rotary phases from each token's time in seconds, and the
bidirectional AV cross-attention built from it (NVlabs/Sana `diffusion/model/nets/sana_video25.py`, Apache-2.0).

The audio tower's norms are `torch.nn.RMSNorm` without an epsilon, as released: it then takes the machine epsilon of the
compute dtype (0.0078 in bfloat16).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def time_rope(x: torch.Tensor, seconds: torch.Tensor, theta: float, time_scale: float) -> torch.Tensor:
    """`x` `[B, heads, N, D]` rotated in pairs (2i, 2i + 1) by the times `seconds` `[B, N]` (phase = seconds * scale * theta^(-2i / D))."""
    inv = theta ** (-torch.arange(0, x.shape[-1], 2, device=x.device, dtype=torch.float32) / x.shape[-1])
    phase = seconds.float()[:, None, :, None] * time_scale * inv
    cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class GatedAttention(nn.Module):
    def __init__(self, query_width: int, context_width: int, inner: int, heads: int, theta: float = 10000.0, time_scale: float = 40.0):
        super().__init__()
        self.heads, self.head_dim = heads, inner // heads
        self.theta, self.time_scale = theta, time_scale
        self.q = nn.Linear(query_width, inner, bias=False)
        self.k = nn.Linear(context_width, inner, bias=False)
        self.v = nn.Linear(context_width, inner, bias=False)
        self.out = nn.Linear(inner, query_width, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(self.head_dim), nn.RMSNorm(self.head_dim)
        self.head_gate = nn.Linear(query_width, heads)

    def forward(self, x: torch.Tensor, context: torch.Tensor, key_mask: torch.Tensor | None = None,
                query_seconds: torch.Tensor | None = None, key_seconds: torch.Tensor | None = None) -> torch.Tensor:
        def split(value: torch.Tensor) -> torch.Tensor:
            return value.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

        q, k, v = self.q_norm(split(self.q(x))), self.k_norm(split(self.k(context))), split(self.v(context))
        if query_seconds is not None:
            q = time_rope(q, query_seconds, self.theta, self.time_scale)
            k = time_rope(k, key_seconds, self.theta, self.time_scale)
        mask = None if key_mask is None else key_mask[:, None, None, :]
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        gate = 2 * self.head_gate(x).sigmoid().transpose(1, 2)[..., None]
        return self.out((z * gate).transpose(1, 2).flatten(-2))


class AVCrossAttention(nn.Module):
    """Each stream reads the other; both directions read the same normalised inputs, modulated per stream (key shift / scale,
    query shift / scale, gate), with time rotary on queries and keys so tokens of the same moment line up."""

    def __init__(self, audio_width: int, video_width: int, heads: int, theta: float = 10000.0, time_scale: float = 40.0):
        super().__init__()
        self.audio_table = nn.Parameter(torch.zeros(5, audio_width))
        self.video_table = nn.Parameter(torch.zeros(5, video_width))
        self.audio_norm = nn.LayerNorm(audio_width, elementwise_affine=False)
        self.video_norm = nn.LayerNorm(video_width, elementwise_affine=False)
        self.to_audio = GatedAttention(audio_width, video_width, audio_width, heads, theta, time_scale)
        self.to_video = GatedAttention(video_width, audio_width, audio_width, heads, theta, time_scale)

    def forward(self, audio: torch.Tensor, video: torch.Tensor, audio_mod: torch.Tensor, video_mod: torch.Tensor,
                audio_seconds: torch.Tensor, video_seconds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        am, vm = audio_mod + self.audio_table[None], video_mod + self.video_table[None]
        an, vn = self.audio_norm(audio), self.video_norm(video)
        audio_query = an * (1 + am[:, 2, None]) + am[:, 3, None]
        video_key = vn * (1 + vm[:, 2, None]) + vm[:, 3, None]
        video_query = vn * (1 + vm[:, 0, None]) + vm[:, 1, None]
        audio_key = an * (1 + am[:, 0, None]) + am[:, 1, None]
        audio_update = self.to_audio(audio_query, video_key, None, audio_seconds, video_seconds)
        video_update = self.to_video(video_query, audio_key, None, video_seconds, audio_seconds)
        return am[:, 4, None] * audio_update, vm[:, 4, None] * video_update
