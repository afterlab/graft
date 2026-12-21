"""The VoxCPM2 networks on plain torch: the MiniCPM-4 stack (LongRoPE, muP scaling, grouped-query attention), the local encoder, the local
DiT with its CFM Euler solver (classifier-free guidance with CFG-Zero*), the scalar quantiser and the stop head. Parameter names are the
checkpoint's. Follows OpenBMB/VoxCPM (Apache-2.0) modules/minicpm4, locenc, locdit and model/voxcpm2.py."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.toolkit.sampling import cfg_mix

from .config import LMConfig, ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        var = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
        return (x * torch.rsqrt(var + self.eps)).to(dtype) * self.weight


def longrope(cfg: LMConfig, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """MiniCPM's LongRoPE cos and sin [L, head_dim] (float32) for integer positions [L]: the inverse frequencies divided by the short
    factors (the long ones when the context is longer than the one trained), times sqrt(1 + log(scale) / log(original))."""
    dim, dev = cfg.head_dim, positions.device
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, device=dev).float() / dim))
    factors = cfg.long_factor if cfg.max_positions > cfg.original_max_positions else cfg.short_factor
    ext = torch.tensor(factors, dtype=torch.float32, device=dev)
    scale = cfg.max_positions / cfg.original_max_positions
    mscale = math.sqrt(1 + math.log(scale) / math.log(cfg.original_max_positions))
    freqs = (positions.float()[:, None] * (1.0 / ext)[None, :]) * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos() * mscale, emb.sin() * mscale


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    dtype = x.dtype
    x = x.float()
    x1, x2 = x.chunk(2, dim=-1)
    return (x * cos + torch.cat((-x2, x1), dim=-1) * sin).to(dtype)


class KVCache:
    """Keys and values of every layer, preallocated for `length` positions; `size` positions are filled."""

    def __init__(self, cfg: LMConfig, length: int, device: torch.device, dtype: torch.dtype):
        shape = (cfg.layers, 2, 1, cfg.kv_heads, length, cfg.head_dim)
        self.kv = torch.zeros(shape, device=device, dtype=dtype)
        self.size = 0

    @property
    def length(self) -> int:
        return self.kv.shape[4]


class Attention(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = cfg.heads, cfg.kv_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden, cfg.heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden, cfg.kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden, cfg.kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.heads * cfg.head_dim, cfg.hidden, bias=False)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None, causal: bool,
                cache: torch.Tensor | None = None, start: int = 0) -> torch.Tensor:
        """x [B, L, D]. With `cache` ([2, B, kv_heads, length, head_dim] of one layer) the keys and values go to positions start..start+L
        and the queries attend to all positions up to theirs."""
        b, n, _ = x.shape
        q = self.q_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, n, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, n, self.kv_heads, self.head_dim).transpose(1, 2)
        if rope is not None:
            q, k = rotate(q, *rope), rotate(k, *rope)
        if cache is not None:
            if start > 0 and n > 1:
                raise ValueError("after the prompt the cache grows one position at a time")
            cache[0, :, :, start : start + n] = k
            cache[1, :, :, start : start + n] = v
            k, v = cache[0, :, :, : start + n], cache[1, :, :, : start + n]
            causal = causal and n > 1
        out = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous(), is_causal=causal, enable_gqa=True)
        return self.o_proj(out.transpose(1, 2).reshape(b, n, self.heads * self.head_dim))


class MLP(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden, cfg.intermediate, bias=False)
        self.up_proj = nn.Linear(cfg.hidden, cfg.intermediate, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate, cfg.hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.self_attn = Attention(cfg)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden, cfg.eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden, cfg.eps)
        self.scale = cfg.residual_scale

    def forward(self, x, rope, causal, cache=None, start=0):
        h = self.self_attn(self.input_layernorm(x), rope, causal, cache, start)
        x = x + h * self.scale if self.scale != 1.0 else x + h
        h = self.mlp(self.post_attention_layernorm(x))
        return x + h * self.scale if self.scale != 1.0 else x + h


class Stack(nn.Module):
    """MiniCPM-4 decoder layers and the final norm (`embed_tokens` when the stack has a vocabulary)."""

    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.vocab > 0:
            self.embed_tokens = nn.Embedding(cfg.vocab, cfg.hidden)
        self.layers = nn.ModuleList(Layer(cfg) for _ in range(cfg.layers))
        self.norm = RMSNorm(cfg.hidden, cfg.eps)

    def forward(self, x: torch.Tensor, *, causal: bool = True, cache: KVCache | None = None) -> torch.Tensor:
        """x [B, L, D] (embeddings). With a cache the positions continue after the filled ones and the cache grows by L."""
        start = cache.size if cache is not None else 0
        if cache is not None and start + x.shape[1] > cache.length:
            raise ValueError(f"the sequence is longer than the {cache.length} positions this run allows")
        rope = None if self.cfg.no_rope else longrope(self.cfg, torch.arange(start, start + x.shape[1], device=x.device))
        for i, layer in enumerate(self.layers):
            x = layer(x, rope, causal, None if cache is None else cache.kv[i], start)
        if cache is not None:
            cache.size = start + x.shape[1]
        return self.norm(x)


class LocalEncoder(nn.Module):
    """A patch of latent frames [B, T, P, D] to one embedding per patch [B, T, H] (a learned token in front, its output taken)."""

    def __init__(self, cfg: LMConfig, feat_dim: int):
        super().__init__()
        self.special_token = nn.Parameter(torch.zeros(1, 1, 1, cfg.hidden))
        self.in_proj = nn.Linear(feat_dim, cfg.hidden, bias=True)
        self.encoder = Stack(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, p, _ = x.shape
        x = self.in_proj(x)
        x = torch.cat([self.special_token.expand(b, t, 1, -1), x], dim=2).reshape(b * t, p + 1, -1)
        return self.encoder(x, causal=False)[:, 0, :].reshape(b, t, -1)


def timestep_embedding(t: torch.Tensor, dim: int, scale: float = 1000.0) -> torch.Tensor:
    """Sinusoidal embedding [N, dim] of t [N], in t's dtype (as upstream)."""
    half = dim // 2
    freqs = torch.exp(torch.arange(half, dtype=t.dtype, device=t.device) * -(math.log(10000) / (half - 1)))
    emb = scale * t[:, None] * freqs[None, :]
    return torch.cat((emb.sin(), emb.cos()), dim=-1)


class TimestepMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim, bias=True)
        self.linear_2 = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class LocalDiT(nn.Module):
    """VoxCPM2's local DiT (V2): the conditions [mu tokens, time, previous patch, noisy patch] through a bidirectional MiniCPM stack."""

    def __init__(self, cfg: LMConfig, feat_dim: int):
        super().__init__()
        self.hidden = cfg.hidden
        self.in_proj = nn.Linear(feat_dim, cfg.hidden, bias=True)
        self.cond_proj = nn.Linear(feat_dim, cfg.hidden, bias=True)
        self.out_proj = nn.Linear(cfg.hidden, feat_dim, bias=True)
        self.time_mlp = TimestepMLP(cfg.hidden)
        self.delta_time_mlp = TimestepMLP(cfg.hidden)
        self.decoder = Stack(cfg)

    def forward(self, x: torch.Tensor, mu: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """x [N, C, P] noisy patch, mu [N, k * H], t and dt [N], cond [N, C, P'] previous patch; the velocity [N, C, P]."""
        x = self.in_proj(x.transpose(1, 2))
        cond = self.cond_proj(cond.transpose(1, 2))
        temb = self.time_mlp(timestep_embedding(t, self.hidden).to(x.dtype)) + self.delta_time_mlp(timestep_embedding(dt, self.hidden).to(x.dtype))
        mu = mu.view(x.shape[0], -1, x.shape[-1])
        h = self.decoder(torch.cat([mu, temb[:, None], cond, x], dim=1), causal=False)
        return self.out_proj(h[:, mu.shape[1] + 1 + cond.shape[1] :]).transpose(1, 2)


class CFM(nn.Module):
    """The conditional flow matching sampler around the local DiT (upstream UnifiedCFM, inference half)."""

    def __init__(self, estimator: LocalDiT, feat_dim: int, mean_mode: bool):
        super().__init__()
        self.estimator = estimator
        self.feat_dim = feat_dim
        self.mean_mode = mean_mode

    def forward(self, mu: torch.Tensor, cond: torch.Tensor, noise: torch.Tensor, steps: int, cfg_value: float,
                sway: float = 1.0) -> torch.Tensor:
        """mu [B, k * H], cond [B, C, P], noise [B, C, P] (the start at t=1); the patch at t=0 [B, C, P]. Euler steps on a sway-sampled
        schedule; the first steps (4 %, at least one) are left at zero velocity and guidance uses the optimised scale (CFG-Zero*)."""
        dtype = mu.dtype
        span = torch.linspace(1, 0, steps + 1, device=mu.device, dtype=dtype)
        span = span + sway * (torch.cos(torch.pi / 2 * span) - 1 + span)
        x, b = noise.to(dtype), mu.shape[0]
        t, dt = span[0], span[0] - span[1]
        zero_steps = max(1, int(len(span) * 0.04))
        mu_in = torch.cat([mu, torch.zeros_like(mu)], dim=0)
        cond_in = torch.cat([cond, cond], dim=0)
        for step in range(1, len(span)):
            if step <= zero_steps:
                v = torch.zeros_like(x)
            else:
                t_in = t.expand(2 * b)
                dt_in = dt.expand(2 * b) if self.mean_mode else torch.zeros_like(t_in)
                out = self.estimator(torch.cat([x, x], dim=0), mu_in, t_in, cond_in, dt_in)
                pos, neg = out[:b], out[b:]
                pf, nf = pos.reshape(b, -1), neg.reshape(b, -1)
                st = ((pf * nf).sum(dim=1, keepdim=True) / ((nf**2).sum(dim=1, keepdim=True) + 1e-8)).view(b, 1, 1)
                v = cfg_mix(pos, neg * st, cfg_value)  # upstream: neg * st + cfg * (pos - neg * st)
            x = x - dt * v
            t = t - dt
            if step < len(span) - 1:
                dt = t - span[step + 1]
        return x


class ScalarQuantizer(nn.Module):
    def __init__(self, dim: int, latent: int, scale: int):
        super().__init__()
        self.in_proj = nn.Linear(dim, latent)
        self.out_proj = nn.Linear(latent, dim)
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(torch.round(torch.tanh(self.in_proj(x)) * self.scale) / self.scale)


class VoxCPM2(nn.Module):
    """The language-model side of VoxCPM2: text-semantic LM, residual acoustic LM, local encoder, local DiT, projections, stop head."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        lm = cfg.lm.hidden
        self.base_lm = Stack(cfg.lm)
        self.residual_lm = Stack(cfg.residual)
        self.feat_encoder = LocalEncoder(cfg.encoder, cfg.feat_dim)
        self.feat_decoder = CFM(LocalDiT(cfg.dit, cfg.feat_dim), cfg.feat_dim, cfg.mean_mode)
        self.fsq_layer = ScalarQuantizer(lm, cfg.fsq_latent, cfg.fsq_scale)
        self.enc_to_lm_proj = nn.Linear(cfg.encoder.hidden, lm)
        self.lm_to_dit_proj = nn.Linear(lm, cfg.dit.hidden)
        self.res_to_dit_proj = nn.Linear(lm, cfg.dit.hidden)
        self.fusion_concat_proj = nn.Linear(lm * 2, lm)
        self.stop_proj = nn.Linear(lm, lm)
        self.stop_head = nn.Linear(lm, 2, bias=False)

    def stop(self, lm_hidden: torch.Tensor) -> torch.Tensor:
        """The stop logits [B, 2] of the LM's hidden state [B, H]."""
        return self.stop_head(F.silu(self.stop_proj(lm_hidden)))

    def embed_audio(self, feats: torch.Tensor) -> torch.Tensor:
        """Latent patches [B, T, P, D] to LM inputs [B, T, H]."""
        return self.enc_to_lm_proj(self.feat_encoder(feats))

    def dit_condition(self, lm_hidden: torch.Tensor, residual_hidden: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.lm_to_dit_proj(lm_hidden), self.res_to_dit_proj(residual_hidden)), dim=-1)
