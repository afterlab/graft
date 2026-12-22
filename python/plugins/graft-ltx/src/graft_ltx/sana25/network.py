"""The SANA-Video 2.5 network (NVlabs/Sana `diffusion/model/nets/sana_video25.py` and `sana_video2.py`, Apache-2.0): the 14.3B vision
tower (40 layers of 4096, hybrid linear / softmax attention, Attention Residuals over blocks of 8) and the 2.6B audio tower (40 layers
of 1408) run in pairs; in each pair the AV cross-attention lets each stream read the other. Both predict `noise - clean`.

Module and parameter names are the release's state dict (`video.*`, `audio.*`), so its files and the comfy_quant repacks load as
they are. The few-step model adds the time-gap embedders (`video.delta_embedder`, `audio.t_delta_embedder`,
`audio.video_t_delta_embedder`) and takes the target sigmas (0 for the release's sampler).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_ltx.sana25.audio import AudioConfig, AudioTower
from graft_ltx.sana25.linear_attn import (
    AttentionResidual, RMSNorm, Rope, TimestepEmbedder, VisionBlock, modulate, rope_angles, softmax_layers,
)

TEMPORAL_STRIDE = 8  # pixel frames per latent frame of the LTX-2.5 VAE (the first latent frame holds one)
TEXT_GROUP = 2560  # one Qwen3-VL-4B hidden state per group of the 15360 text features
TEXT_LAYERS = 6  # hidden states of the text encoder in the text features


@dataclass(frozen=True)
class NetConfig:
    depth: int = 40
    hidden_size: int = 4096
    num_heads: int = 32
    in_channels: int = 128
    linear_head_dim: int = 128
    softmax_head_dim: int = 256
    text_channels: int = 15360
    text_group_channels: int = TEXT_GROUP
    attn_res_block_size: int = 8
    mlp_ratio: float = 4.0
    fewstep: bool = False
    audio: AudioConfig = field(default_factory=AudioConfig)


def config_from(shapes: dict[str, tuple[int, ...]]) -> NetConfig:
    """The sizes of a file's tensors (names without a prefix)."""
    depth = 1 + max(int(k.split(".")[2]) for k in shapes if k.startswith("video.blocks."))
    hidden, in_channels = shapes["video.x_embedder.proj.weight"][:2]
    heads_audio = shapes["audio.blocks.0.attn.head_gate.weight"][0]
    audio_width = shapes["audio.x_embedder.weight"][0]
    audio_depth = 1 + max(int(k.split(".")[2]) for k in shapes if k.startswith("audio.blocks."))
    text = shapes["video.text_conditioning_projection.projection.weight"][1]
    linear_head = next((shapes[k][0] for k in shapes if k.startswith("video.blocks.") and k.endswith(".attn.o_norm.weight")), 128)
    audio = AudioConfig(latent_channels=shapes["audio.x_embedder.weight"][1], hidden_size=audio_width, depth=audio_depth, num_heads=heads_audio,
                        video_hidden_size=hidden, text_channels=text)
    return NetConfig(depth=depth, hidden_size=hidden, num_heads=hidden // 128, in_channels=in_channels, linear_head_dim=linear_head,
                     softmax_head_dim=min(256, hidden), text_channels=text, text_group_channels=text // TEXT_LAYERS, fewstep="video.delta_embedder.mlp.0.weight" in shapes, audio=audio)


class TextProjection(nn.Module):
    """Per-layer RMS normalisation of the multi-layer text features, then a projection to the tower's width."""

    def __init__(self, width: int, text: int, group: int, eps: float = 1e-6):
        super().__init__()
        self.group, self.eps = group, eps
        self.scale = (width / text) ** 0.5
        self.projection = nn.Linear(text, width, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        grouped = x.unflatten(-1, (-1, self.group))
        grouped = grouped * torch.rsqrt(grouped.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)
        out = self.projection(grouped.flatten(-2) * self.scale)
        return out * mask[..., None].to(out.dtype)


class CaptionMlp(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(width, width), nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class CaptionEmbedder(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.y_proj = CaptionMlp(width)


class PatchEmbed(nn.Module):
    def __init__(self, channels: int, width: int):
        super().__init__()
        self.proj = nn.Conv3d(channels, width, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class FinalLayer(nn.Module):
    def __init__(self, width: int, channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(width, channels)
        self.scale_shift_table = nn.Parameter(torch.zeros(2, width))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        shift, scale = (self.scale_shift_table[None] + t[:, None]).chunk(2, dim=1)
        return self.linear(modulate(self.norm_final(x), shift, scale))


class VisionTower(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        w = cfg.hidden_size
        self.config = cfg
        self.x_embedder = PatchEmbed(cfg.in_channels, w)
        self.t_embedder = TimestepEmbedder(w)
        if cfg.fewstep:
            self.delta_embedder = TimestepEmbedder(w)
        self.t_block = nn.Sequential(nn.SiLU(), nn.Linear(w, 6 * w))
        self.y_embedder = CaptionEmbedder(w)
        self.attention_y_norm = RMSNorm(w, eps=1e-5)
        self.text_conditioning_projection = TextProjection(w, cfg.text_channels, cfg.text_group_channels)
        anchors = set(softmax_layers(cfg.depth))
        self.attention_types = ["softmax" if i in anchors else "linear" for i in range(cfg.depth)]
        self.blocks = nn.ModuleList([VisionBlock(w, cfg.num_heads, kind, cfg.linear_head_dim, cfg.softmax_head_dim, cfg.mlp_ratio)
                                     for kind in self.attention_types])
        self.final_layer = FinalLayer(w, cfg.in_channels)
        self.attn_res = AttentionResidual(w)


def video_token_seconds(grid: tuple[int, int, int], fps: torch.Tensor, stride: int = TEMPORAL_STRIDE) -> torch.Tensor:
    """`[B, N]` time of every video token: latent frame 0 at 0, frame k > 0 at the centre of its pixel frames, stride k - (stride - 1) / 2."""
    frames = torch.arange(grid[0], device=fps.device, dtype=torch.float32)
    centres = torch.where(frames == 0, frames, frames * stride - (stride - 1) / 2)
    return (centres[None] / fps[:, None]).repeat_interleave(grid[1] * grid[2], dim=1)


class SanaVideo25(nn.Module):
    """The joint model: `forward(video [B, 128, T, h, w], audio [B, N, 64], sigmas [B], text [B, L, 15360], mask [B, L], fps [B])`
    returns the velocities of both streams (float32)."""

    def __init__(self, cfg: NetConfig):
        super().__init__()
        if cfg.audio.depth != cfg.depth or cfg.audio.video_hidden_size != cfg.hidden_size:
            raise ValueError("every audio layer pairs with one vision layer of the same width")
        self.config = cfg
        self.video = VisionTower(cfg)
        self.audio = AudioTower(cfg.audio, cfg.fewstep)

    @property
    def fewstep(self) -> bool:
        return self.config.fewstep

    def forward(self, video: torch.Tensor, audio: torch.Tensor, video_sigma: torch.Tensor, audio_sigma: torch.Tensor, text: torch.Tensor,
                text_mask: torch.Tensor, fps: torch.Tensor, target_video_sigma: torch.Tensor | None = None,
                target_audio_sigma: torch.Tensor | None = None, check: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        if self.fewstep != (target_video_sigma is not None and target_audio_sigma is not None):
            raise ValueError("target sigmas are needed by the few-step model and only taken by it")
        v, s, cfg = self.video, self.audio, self.config
        dtype = v.final_layer.scale_shift_table.dtype
        batch = video.shape[0]
        mask = text_mask.bool()
        full = bool(mask.all())
        x = video.to(dtype)
        grid = tuple(int(n) for n in x.shape[-3:])
        x = v.x_embedder(x)
        ropes = {"linear": Rope(rope_angles(cfg.linear_head_dim, grid, x.device), dtype),
                 "softmax": Rope(rope_angles(cfg.softmax_head_dim, grid, x.device), dtype)}
        t = v.t_embedder((video_sigma.float() * 1000).long().float())
        if self.fewstep:
            t = t + v.delta_embedder((video_sigma.float() - target_video_sigma.float()) * 1000).to(t.dtype)
        t0 = v.t_block(t)
        y = v.y_embedder.y_proj(v.text_conditioning_projection(text.to(dtype), mask)[:, None])
        y = v.attention_y_norm(y)
        y_mask = None if full else mask

        a = s.x_embedder(audio.to(dtype))
        audio_text = s.y_proj(s.y_norm(text.masked_fill(~mask[..., None], 0).to(a.dtype)))
        gaps = ((audio_sigma - target_audio_sigma, video_sigma - target_video_sigma) if self.fewstep else (None, None))
        modulation = s.modulation(audio_sigma, video_sigma, a.dtype, *gaps)
        audio_seconds = s.seconds(batch, audio.shape[1], audio.device)
        video_seconds = video_token_seconds(grid, fps.float().to(x.device))
        key_mask = None if full else mask

        res = v.attn_res
        sources, partial = [x], None
        for i, (vb, ab) in enumerate(zip(v.blocks, s.blocks)):
            if check is not None:
                check()
            h = res.attend(res.attn_proj, sources, partial)

            def between(delta: torch.Tensor, h=h, ab=ab, partial=partial) -> tuple[torch.Tensor, torch.Tensor]:
                nonlocal a
                video_update, a = ab(a, modulation, audio_text, key_mask, audio_seconds, video_seconds, h + delta)
                delta = delta + video_update
                return delta, res.attend(res.mlp_proj, sources, delta if partial is None else partial + delta)

            delta, mlp = vb(h, y, t0, y_mask, ropes[v.attention_types[i]], between)
            partial = delta + mlp if partial is None else partial + delta + mlp
            if (i + 1) % cfg.attn_res_block_size == 0 or i == cfg.depth - 1:
                sources.append(partial)
                partial = None
        x = res.attend(res.final_proj, sources)
        out = v.final_layer(x, t)  # [B, N, C]
        video_out = out.transpose(1, 2).reshape(batch, -1, *grid)
        audio_out = s.proj_out(s.norm_out(a))
        return video_out.float(), audio_out.float()
