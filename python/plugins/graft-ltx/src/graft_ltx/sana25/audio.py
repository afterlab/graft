"""The SANA-Video 2.5 audio tower (NVlabs/Sana `diffusion/model/nets/sana_video25.py`, Apache-2.0): 40 layers of 1408 wide, 22
heads, one per vision layer; tokens are 64 values (the H3 audio VAE's 32 channels of the left, then the right channel), 40 per
second; its own text projection of the raw Qwen3-VL features; time rotary in seconds."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from graft_ltx.sana25.av_cross import AVCrossAttention, GatedAttention


@dataclass(frozen=True)
class AudioConfig:
    latent_channels: int = 64
    hidden_size: int = 1408
    depth: int = 40
    num_heads: int = 22
    video_hidden_size: int = 4096
    text_channels: int = 15360
    mlp_ratio: float = 4.0
    rope_theta: float = 10000.0
    rope_time_scale: float = 40.0
    tokens_per_second: float = 40.0


def time_features(sigma: torch.Tensor) -> torch.Tensor:
    """`[B, 128]` float32: cos and sin of sigma * 1000 at 64 frequencies."""
    frequencies = torch.exp(-math.log(10000.0) * torch.arange(64, device=sigma.device) / 64)
    angles = sigma.float()[:, None] * 1000.0 * frequencies[None]
    return torch.cat((angles.cos(), angles.sin()), -1)


def _embedder(width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(128, width), nn.SiLU(), nn.Linear(width, width))


class Mlp(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(width, hidden, bias=False), nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class AudioBlock(nn.Module):
    def __init__(self, cfg: AudioConfig):
        super().__init__()
        d = cfg.hidden_size
        self.scale_shift_table = nn.Parameter(torch.zeros(9, d))  # (shift, scale, gate) x (attn, cross_attn, mlp)
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = GatedAttention(d, d, d, cfg.num_heads, cfg.rope_theta, cfg.rope_time_scale)
        self.cross_attn = GatedAttention(d, d, d, cfg.num_heads)
        self.av_cross_attn = AVCrossAttention(d, cfg.video_hidden_size, cfg.num_heads, cfg.rope_theta, cfg.rope_time_scale)
        self.mlp = Mlp(d, int(d * cfg.mlp_ratio))

    def forward(self, a: torch.Tensor, modulation: tuple[torch.Tensor, ...], text: torch.Tensor, text_mask: torch.Tensor,
                audio_seconds: torch.Tensor, video_seconds: torch.Tensor, video: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One audio layer beside the vision layer whose attention output is `video` (its input plus the attention delta);
        returns (the update for the vision delta, the audio tokens after this layer)."""
        audio_mod, av_audio_mod, av_video_mod = modulation
        ssg = (audio_mod + self.scale_shift_table[None]).unflatten(1, (3, 3))

        def mod(norm: nn.Module, value: torch.Tensor, index: int) -> torch.Tensor:
            shift, scale, _ = ssg[:, index].unbind(1)
            return norm(value) * (1 + scale[:, None]) + shift[:, None]

        def res(value: torch.Tensor, delta: torch.Tensor, index: int) -> torch.Tensor:
            return value + ssg[:, index, 2, None] * delta

        x = mod(self.norm1, a, 0)
        a = res(a, self.attn(x, x, None, audio_seconds, audio_seconds), 0)
        a = res(a, self.cross_attn(mod(self.norm2, a, 1), text, text_mask), 1)
        audio_update, video_update = self.av_cross_attn(a, video, av_audio_mod, av_video_mod, audio_seconds, video_seconds)
        a = a + audio_update
        return video_update, res(a, self.mlp(mod(self.norm3, a, 2)), 2)


class Layers(nn.Module):
    """The audio layers, named `blocks.0`, `blocks.1`, ... as in the release, but no `ModuleList`: each runs inside the call of the video
    layer of its depth (between its attention and its MLP), so the weight streamer must not take them for blocks of their own (a block's
    weights are bound for its own call only). When the model streams they stay on the card with the rest."""

    def __init__(self, layers: list[nn.Module]):
        super().__init__()
        for i, layer in enumerate(layers):
            self.add_module(str(i), layer)

    def __getitem__(self, i: int) -> nn.Module:
        return self._modules[str(i)]

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules.values())


class AudioTower(nn.Module):
    def __init__(self, cfg: AudioConfig, fewstep: bool):
        super().__init__()
        self.config = cfg
        d, v = cfg.hidden_size, cfg.video_hidden_size
        self.x_embedder = nn.Linear(cfg.latent_channels, d)
        self.y_norm = nn.RMSNorm(cfg.text_channels)
        self.y_proj = nn.Linear(cfg.text_channels, d, bias=False)
        self.t_embedder, self.video_t_embedder = _embedder(d), _embedder(d)
        if fewstep:
            self.t_delta_embedder, self.video_t_delta_embedder = _embedder(d), _embedder(d)
        self.t_block = nn.Linear(d, 9 * d)
        self.av_audio_affine, self.av_video_affine = nn.Linear(d, 4 * d), nn.Linear(d, 4 * v)
        self.av_audio_gate, self.av_video_gate = nn.Linear(d, d), nn.Linear(d, v)
        self.blocks = Layers([AudioBlock(cfg) for _ in range(cfg.depth)])
        self.norm_out = nn.LayerNorm(d, elementwise_affine=False)
        self.proj_out = nn.Linear(d, cfg.latent_channels)

    def modulation(self, audio_sigma: torch.Tensor, video_sigma: torch.Tensor, dtype: torch.dtype,
                   audio_gap: torch.Tensor | None = None, video_gap: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
        """(the layers' own modulation `[B, 9, d]`, the AV terms of the audio `[B, 5, d]` and of the video `[B, 5, v]`): a stream's
        query / key terms follow its own noise level, its gate the other's. The few-step model adds the gaps sigma - target."""
        d, v = self.config.hidden_size, self.config.video_hidden_size
        ta = self.t_embedder(time_features(audio_sigma).to(dtype))
        tv = self.video_t_embedder(time_features(video_sigma).to(dtype))
        if audio_gap is not None:
            ta = ta + self.t_delta_embedder(time_features(audio_gap).to(dtype))
            tv = tv + self.video_t_delta_embedder(time_features(video_gap).to(dtype))
        ta, tv = F.silu(ta), F.silu(tv)
        audio_mod = self.t_block(ta).unflatten(-1, (9, d))
        av_audio = torch.cat((self.av_audio_affine(ta).unflatten(-1, (4, d)), self.av_audio_gate(tv)[:, None]), 1)
        av_video = torch.cat((self.av_video_affine(tv).unflatten(-1, (4, v)), self.av_video_gate(ta)[:, None]), 1)
        return audio_mod, av_audio, av_video

    def seconds(self, batch: int, tokens: int, device: torch.device) -> torch.Tensor:
        rate = self.config.tokens_per_second
        return ((torch.arange(tokens, device=device, dtype=torch.float32) + 0.5) / rate)[None].expand(batch, -1)
