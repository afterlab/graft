"""The YuE2 network: an AR-NAR Mixture-of-Transformers over one token sequence.

Each of the 28 decoder layers holds two weight sets that share one attention: the AR set (`self_attn`, `mlp`) runs the
causal language model (ABC planning and semantic codec tokens), the NAR set (`nar_self_attn`, `nar_mlp`) predicts
the flow-matching velocity of the acoustic latents, attending to the AR prefix's keys and values. Qwen3-style blocks:
RMSNorm, q/k norms, RoPE (theta 1e6), grouped-query attention, SwiGLU.

Ported from multimodal-art-projection/YuE `src/yue2/modeling_yue2.py` and `nar.py` (Apache-2.0; configs/yue2/SOURCE.md),
names kept so the checkpoint loads as it is; transformers' model classes and generation loop are not used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention


@dataclass(frozen=True)
class Config:
    hidden: int = 2048
    layers: int = 28
    heads: int = 16
    kv_heads: int = 8
    head_dim: int = 128
    intermediate: int = 6144
    vocab: int = 184704
    latent_dim: int = 64
    max_latent_frames: int = 24576
    rms_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    timestep_shift: float = 1.0

    @classmethod
    def from_shapes(cls, shapes: dict[str, tuple[int, ...]], config: dict | None = None) -> Config:
        config = config or {}
        layers = 1 + max(int(k.split(".")[2]) for k in shapes if k.startswith("model.layers."))
        head_dim = shapes["model.layers.0.self_attn.q_norm.weight"][0]
        vocab, hidden = shapes["model.embed_tokens.weight"]
        return cls(hidden=hidden, layers=layers, heads=shapes["model.layers.0.self_attn.q_proj.weight"][0] // head_dim,
                   kv_heads=shapes["model.layers.0.self_attn.k_proj.weight"][0] // head_dim, head_dim=head_dim,
                   intermediate=shapes["model.layers.0.mlp.gate_proj.weight"][0], vocab=vocab,
                   latent_dim=shapes["llm2vae.weight"][0], max_latent_frames=shapes["latent_pos_embed.pe"][0],
                   rms_eps=float(config.get("rms_norm_eps", 1e-6)), rope_theta=float(config.get("rope_theta", 1_000_000.0)),
                   timestep_shift=float(config.get("timestep_shift", 1.0)))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


def rope(positions: torch.Tensor, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos, sin `[..., S, head_dim / 2]` in float32 for integer positions."""
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device) / head_dim))
    angles = positions.float().unsqueeze(-1) * inv
    return angles.cos(), angles.sin()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = c.heads, c.kv_heads, c.head_dim
        self.q_proj = nn.Linear(c.hidden, c.heads * c.head_dim, bias=False)
        self.k_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.heads * c.head_dim, c.hidden, bias=False)
        self.q_norm = RMSNorm(c.head_dim, c.rms_eps)
        self.k_norm = RMSNorm(c.head_dim, c.rms_eps)

    def qkv(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """`[B, S, hidden]` -> q `[B, H, S, D]`, k and v `[B, KV, S, D]` (normed, rotated)."""
        b, s, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, s, self.heads, self.head_dim))
        k = self.k_norm(self.k_proj(x).view(b, s, self.kv_heads, self.head_dim))
        v = self.v_proj(x).view(b, s, self.kv_heads, self.head_dim)
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
        return _rotate(q, cos, sin).transpose(1, 2), _rotate(k, cos, sin).transpose(1, 2), v.transpose(1, 2)

    def attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, causal: bool = False, mask=None) -> torch.Tensor:
        """Grouped-query attention, then the output projection: `[B, S, hidden]`."""
        groups = self.heads // self.kv_heads
        if groups > 1:
            k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
        out = attention(q, k, v, mask=mask, causal=causal)
        return self.o_proj(out.transpose(1, 2).flatten(2))


class MLP(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden, c.intermediate, bias=False)
        self.up_proj = nn.Linear(c.hidden, c.intermediate, bias=False)
        self.down_proj = nn.Linear(c.intermediate, c.hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.input_layernorm = RMSNorm(c.hidden, c.rms_eps)
        self.self_attn = Attention(c)
        self.post_attention_layernorm = RMSNorm(c.hidden, c.rms_eps)
        self.mlp = MLP(c)
        self.nar_input_layernorm = RMSNorm(c.hidden, c.rms_eps)
        self.nar_self_attn = Attention(c)
        self.nar_pre_mlp_layernorm = RMSNorm(c.hidden, c.rms_eps)
        self.nar_mlp = MLP(c)


class Backbone(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(c.vocab, c.hidden)
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.layers))
        self.norm = RMSNorm(c.hidden, c.rms_eps)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden: int, freq: int = 256):
        super().__init__()
        self.freq = freq
        self.mlp = nn.Sequential(nn.Linear(freq, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(self.mlp[0].weight.dtype))


class AudioPositions(nn.Module):
    """Fixed sinusoidal positions of the latent frames (stored in the file as `latent_pos_embed.pe`)."""

    def __init__(self, frames: int, hidden: int):
        super().__init__()
        pe = torch.zeros(frames, hidden)
        pos = torch.arange(frames, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, hidden, 2, dtype=torch.float32) * (-math.log(10000.0) / hidden))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)


class YuE2(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.config = c
        self.model = Backbone(c)
        self.lm_head = nn.Linear(c.hidden, c.vocab, bias=False)
        self.llm2vae = nn.Linear(c.hidden, c.latent_dim)
        self.vae2llm = nn.Linear(c.latent_dim, c.hidden)
        self.time_embedder = TimestepEmbedder(c.hidden)
        self.latent_pos_embed = AudioPositions(c.max_latent_frames, c.hidden)

    @property
    def device(self) -> torch.device:
        return self.lm_head.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.lm_head.weight.dtype

    def rope(self, positions: torch.Tensor):
        return rope(positions, self.config.head_dim, self.config.rope_theta)

    def ar_forward(self, ids: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        """The causal LM on `ids` `[1, S]` appended after what `cache` holds; returns the last position's logits `[1, V]`."""
        start = cache.length if cache is not None else 0
        s = ids.shape[1]
        cos, sin = self.rope(torch.arange(start, start + s, device=ids.device))
        x = self.model.embed_tokens(ids)
        for i, layer in enumerate(self.model.layers):
            q, k, v = layer.self_attn.qkv(layer.input_layernorm(x), cos, sin)
            if cache is not None:
                k, v = cache.append(i, k, v)
            # a prefill of an empty cache is plainly causal; one decoded token sees every cached position
            mask = None
            if start and s > 1:
                mask = torch.arange(start + s, device=ids.device)[None, :] <= torch.arange(start, start + s, device=ids.device)[:, None]
            x = x + layer.self_attn.attend(q, k, v, causal=start == 0 and s > 1, mask=mask)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.lm_head(self.model.norm(x[:, -1:]))[:, -1]

    def shifted_time(self, raw_t: float) -> torch.Tensor:
        t = torch.sigmoid(torch.tensor(raw_t, dtype=self.dtype, device=self.device))
        shift = self.config.timestep_shift
        return shift * t / (1 + (shift - 1) * t)


class KVCache:
    """Append-only keys and values of one sequence, `[1, KV, capacity, D]` per layer, allocated once."""

    def __init__(self, model: YuE2, capacity: int):
        c = model.config
        shape = (1, c.kv_heads, capacity, c.head_dim)
        self.k = [torch.empty(shape, dtype=model.dtype, device=model.device) for _ in range(c.layers)]
        self.v = [torch.empty(shape, dtype=model.dtype, device=model.device) for _ in range(c.layers)]
        self.capacity, self.length, self._layers = capacity, 0, c.layers

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        end = self.length + k.shape[2]
        if end > self.capacity:
            raise ValueError(f"the key/value cache holds {self.capacity} tokens, {end} were asked for")
        self.k[layer][:, :, self.length:end] = k
        self.v[layer][:, :, self.length:end] = v
        if layer == self._layers - 1:
            self.length = end
        return self.k[layer][:, :, :end], self.v[layer][:, :, :end]
