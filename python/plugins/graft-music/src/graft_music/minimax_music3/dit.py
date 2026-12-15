"""The MiniMax Music 3 flow-matching transformer (2.4B) and its condition encoder, on the single-file DiT names.

The condition encoder mixes each frame's eight hidden states (global + seven local) with learned softmax weights,
projects them and resamples them nearest from 25 frames/s to the latent rate (44,100 / 512). The transformer takes
`[latent, zeros, condition]` along channels, a time token in front, partial rotary positions (the first 32 dims of
each 64-wide head) and predicts the flow velocity; time runs from 0 (noise) to 1 (data).

Canonical names are the single-file DiT's (fused `to_qkv`, `pre_norm.gamma/beta`, `ff.ff.0.proj`), so its int8
linears load as they are; diffusers `transformer` + `condition_encoder` names are converted (`convert`). Ported from
diffusers `MiniMaxMusic3Transformer1DModel` and `MiniMaxMusic3ConditionEncoder` (Apache-2.0; configs/minimax_music3/SOURCE.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention
from graft_music.minimax_music3 import protocol as p


@dataclass(frozen=True)
class Config:
    channels: int = 128
    condition: int = 2048
    layers: int = 36
    heads: int = 32
    head_dim: int = 64
    ff_inner: int = 8192
    rotary: int = 32
    fourier: int = 256
    cond_hidden: int = 4096
    cond_layers: int = 8

    @classmethod
    def from_shapes(cls, s: dict[str, tuple[int, ...]]) -> Config:
        t = "diffusion_transformer."
        layers = 1 + max(int(k.split(".")[3]) for k in s if k.startswith(t + "transformer.layers."))
        inner, concat = s[t + "transformer.project_in.weight"]
        channels = s[t + "postprocess_conv.weight"][0]
        rotary = 2 * s[t + "transformer.rotary_pos_emb.inv_freq"][0] if t + "transformer.rotary_pos_emb.inv_freq" in s else 32
        head_dim = 64
        return cls(channels=channels, condition=concat - 2 * channels, layers=layers, heads=inner // head_dim, head_dim=head_dim,
                   ff_inner=s[t + "transformer.layers.0.ff.ff.2.weight"][1], rotary=rotary,
                   fourier=2 * s[t + "timestep_features.weight"][0], cond_hidden=s["latent_conditioners.0.weight"][1],
                   cond_layers=s["cond_layer_logits"][0])


class LayerNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (x.shape[-1],), self.gamma, self.beta, 1e-5)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        self.to_qkv = nn.Linear(dim, 3 * heads * head_dim, bias=False)
        self.to_out = nn.Linear(heads * head_dim, dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        q, k, v = (t.view(b, s, self.heads, self.head_dim) for t in self.to_qkv(x).chunk(3, dim=-1))
        q, k = _partial_rotary(q, cos, sin), _partial_rotary(k, cos, sin)
        out = attention(q, k, v, layout="bshd")
        return self.to_out(out.flatten(2, 3).to(q.dtype))


def _partial_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    dim = cos.shape[-1]
    c, s = cos[:, None, :].to(x.dtype), sin[:, None, :].to(x.dtype)
    rot = x[..., :dim]
    first, second = rot.chunk(2, dim=-1)
    rot = rot * c + torch.cat((-second, first), dim=-1) * s
    return torch.cat((rot, x[..., dim:]), dim=-1)


def rotary(length: int, dim: int, device: torch.device, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    freqs = torch.outer(torch.arange(length, device=device, dtype=torch.float32), inv)
    freqs = torch.cat((freqs, freqs), dim=-1)
    return freqs.cos().contiguous(), freqs.sin().contiguous()


class GLU(nn.Module):
    def __init__(self, dim: int, inner: int):
        super().__init__()
        self.proj = nn.Linear(dim, 2 * inner)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value, gate = self.proj(x).chunk(2, dim=-1)
        return value * F.silu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim: int, inner: int):
        super().__init__()
        self.ff = nn.ModuleList([GLU(dim, inner), nn.Identity(), nn.Linear(inner, dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff[2](self.ff[0](x))


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        dim = c.heads * c.head_dim
        self.pre_norm = LayerNorm(dim)
        self.self_attn = Attention(dim, c.heads, c.head_dim)
        self.ff_norm = LayerNorm(dim)
        self.ff = FeedForward(dim, c.ff_inner)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.pre_norm(x), cos, sin)
        return x + self.ff(self.ff_norm(x))


class Inner(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        dim, concat = c.heads * c.head_dim, 2 * c.channels + c.condition
        self.project_in = nn.Linear(concat, dim, bias=False)
        self.layers = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.project_out = nn.Linear(dim, c.channels, bias=False)


class Fourier(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim // 2, 1))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        angles = 2.0 * math.pi * t.unsqueeze(-1) @ self.weight.T
        return torch.cat((angles.cos(), angles.sin()), dim=-1)


class Transformer(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        dim, concat = c.heads * c.head_dim, 2 * c.channels + c.condition
        self.rotary_dim = c.rotary
        self.timestep_features = Fourier(c.fourier)
        self.to_timestep_embed = nn.Sequential(nn.Linear(c.fourier, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.preprocess_conv = nn.Conv1d(concat, concat, 1, bias=False)
        self.transformer = Inner(c)
        self.postprocess_conv = nn.Conv1d(c.channels, c.channels, 1, bias=False)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Noisy latents `[B, C, L]`, time `[B]` (0 noise .. 1 data), condition `[B, L, condition]` -> velocity `[B, C, L]`."""
        h = torch.cat((x, torch.zeros_like(x), cond.transpose(1, 2)), dim=1)
        h = (self.preprocess_conv(h) + h).transpose(1, 2)
        temb = self.to_timestep_embed(self.timestep_features(t))
        h = self.transformer.project_in(h)
        h = torch.cat((temb.unsqueeze(1), h), dim=1)
        cos, sin = rotary(h.shape[1], self.rotary_dim, h.device)
        for block in self.transformer.layers:
            h = block(h, cos, sin)
        h = self.transformer.project_out(h[:, 1:]).transpose(1, 2)
        return self.postprocess_conv(h) + h


class MusicDiT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.config = c
        self.cond_layer_logits = nn.Parameter(torch.zeros(c.cond_layers))
        self.cond_layer_scale = nn.Parameter(torch.ones(1))
        self.latent_conditioners = nn.ModuleList([nn.Conv1d(c.cond_hidden, c.condition, 3, padding=1)])
        self.diffusion_transformer = Transformer(c)

    @property
    def device(self) -> torch.device:
        return self.cond_layer_scale.device

    @property
    def dtype(self) -> torch.dtype:
        return self.cond_layer_scale.dtype

    def condition(self, frames: torch.Tensor) -> torch.Tensor:
        """Frame hidden states `[B, F, layers * hidden]` -> latent-aligned condition `[B, latent_length(F), condition]`."""
        c = self.config
        b, n, _ = frames.shape
        h = frames.to(self.device, self.dtype).transpose(1, 2).reshape(b, c.cond_layers, c.cond_hidden, n)
        weights = torch.softmax(self.cond_layer_logits, dim=0).to(h.dtype)
        h = torch.einsum("blht,l->bht", h, weights)
        h = self.latent_conditioners[0](self.cond_layer_scale.to(h.dtype) * h)
        h = F.interpolate(h, size=p.latent_length(n), mode="nearest")
        return h.transpose(1, 2)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.diffusion_transformer(x, t, cond)


SKIP = ("diffusion_transformer.transformer.rotary_pos_emb.inv_freq",)

_DIFFUSERS = {
    "time_proj.weight": "diffusion_transformer.timestep_features.weight",
    "time_embed.linear_1.weight": "diffusion_transformer.to_timestep_embed.0.weight",
    "time_embed.linear_1.bias": "diffusion_transformer.to_timestep_embed.0.bias",
    "time_embed.linear_2.weight": "diffusion_transformer.to_timestep_embed.2.weight",
    "time_embed.linear_2.bias": "diffusion_transformer.to_timestep_embed.2.bias",
    "preprocess_conv.weight": "diffusion_transformer.preprocess_conv.weight",
    "postprocess_conv.weight": "diffusion_transformer.postprocess_conv.weight",
    "proj_in.weight": "diffusion_transformer.transformer.project_in.weight",
    "proj_out.weight": "diffusion_transformer.transformer.project_out.weight",
    "condition_encoder.layer_weight_logits": "cond_layer_logits",
    "condition_encoder.layer_scale": "cond_layer_scale",
    "condition_encoder.proj.weight": "latent_conditioners.0.weight",
    "condition_encoder.proj.bias": "latent_conditioners.0.bias",
}
_BLOCK = {"norm1.weight": "pre_norm.gamma", "norm1.bias": "pre_norm.beta", "norm2.weight": "ff_norm.gamma", "norm2.bias": "ff_norm.beta",
          "attn.to_out.0.weight": "self_attn.to_out.weight", "ff_in.weight": "ff.ff.0.proj.weight", "ff_in.bias": "ff.ff.0.proj.bias",
          "ff_out.weight": "ff.ff.2.weight", "ff_out.bias": "ff.ff.2.bias"}


def layout(keys) -> str:
    keys = set(keys)
    if "diffusion_transformer.preprocess_conv.weight" in keys and "latent_conditioners.0.weight" in keys:
        return "single"
    if "transformer_blocks.0.ff_in.weight" in keys:
        return "diffusers" if "condition_encoder.proj.weight" in keys else "diffusers_no_condition"
    return "unknown"


def convert(state: dict[str, Any]) -> dict[str, Any]:
    """Single-file or diffusers (`transformer` names + `condition_encoder.` names) -> canonical (consumes `state`)."""
    kind = layout(state)
    if kind == "single":
        for key in SKIP:
            state.pop(key, None)
        return state
    if kind == "diffusers_no_condition":
        raise ValueError("the diffusers transformer needs its condition_encoder weights too")
    if kind == "unknown":
        raise ValueError("not a MiniMax Music 3 DiT file")
    out = {new: state.pop(old) for old, new in _DIFFUSERS.items() if old in state}
    blocks = sorted({int(k.split(".")[1]) for k in state if k.startswith("transformer_blocks.")})
    for i in blocks:
        src, dst = f"transformer_blocks.{i}.", f"diffusion_transformer.transformer.layers.{i}."
        out[dst + "self_attn.to_qkv.weight"] = torch.cat([state.pop(src + f"attn.to_{n}.weight") for n in "qkv"], 0)
        for old, new in _BLOCK.items():
            out[dst + new] = state.pop(src + old)
    if state:
        raise ValueError(f"unconverted DiT keys: {sorted(state)[:5]}")
    return out
