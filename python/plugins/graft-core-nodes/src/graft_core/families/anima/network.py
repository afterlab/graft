"""The Anima networks in the original single-file key layout (`net.*` / `model.diffusion_model.*`), so weights and LoRA
names need no conversion:

- `AnimaDiT`: the Cosmos-Predict2 2B text-to-image DiT (28 blocks, width 2048, 16 heads of 128, self attention with 3-D
  RoPE, cross attention to 1024-wide text tokens, GELU MLP 8192, AdaLN-LoRA 256 shared with the time embedding), patch 1x2x2
  over the 16-channel latent plus a zero padding-mask channel (68 inputs).
- `LLMAdapter` (`llm_adapter.*`): 6 blocks of width 1024 whose queries are learned T5 token embeddings that attend to Qwen3
  0.6B hidden states (RoPE on both sides), output zero-padded to 512 tokens: the DiT's cross-attention context.

Maths follows diffusers' `CosmosTransformer3DModel` and `AnimaTextConditioner` (Apache-2.0, SOURCE.md); every attention goes
through `components.attention.attention` and the block loop through `patches.run_blocks("anima", ...)` (seam SM17), so a run
with no backend or patch is the plain computation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention
from graft_core.patches import PatchContext, point, run_blocks

BLOCKS = "anima"  # run_blocks hook name: anima.block.<i>.post
PRE_BLOCKS = "anima.pre_blocks"


@dataclass(frozen=True)
class AdapterConfig:
    dim: int = 1024  # model and target width (the T5 embedding table's width)
    source_dim: int = 1024  # Qwen3 hidden size
    layers: int = 6
    heads: int = 16
    vocab: int = 32128
    mlp: int = 4096
    self_attention: bool = True
    min_length: int = 512  # output tokens (zero padded)


@dataclass(frozen=True)
class AnimaConfig:
    in_channels: int = 16
    out_channels: int = 16
    dim: int = 2048
    heads: int = 16
    head_dim: int = 128
    layers: int = 28
    mlp: int = 8192
    context_dim: int = 1024
    adaln_lora: int = 256
    patch: tuple[int, int, int] = (1, 2, 2)
    rope_scale: tuple[float, float, float] = (1.0, 4.0, 4.0)  # (t, h, w) NTK factors of Cosmos-Predict2 text-to-image
    padding_mask: bool = True  # a zero channel concatenated to the latent
    qk_eps: float = 1e-6  # q/k RMSNorm epsilon of the original network (diffusers' Attention uses 1e-5)
    adapter: AdapterConfig | None = field(default_factory=AdapterConfig)


class RMSNorm(nn.Module):
    """RMSNorm computed in float32, cast to the weight's dtype before the scale (diffusers' `RMSNorm`)."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        if self.weight.dtype in (torch.float16, torch.bfloat16):
            x = x.to(self.weight.dtype)
        return x * self.weight


def timestep_features(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal features of the model time (cos half first; diffusers' `Timesteps(flip_sin_to_cos=True, shift 0)`)."""
    half = dim // 2
    exponent = -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    emb = t.reshape(-1, 1).float() * torch.exp(exponent)[None]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    return torch.cat([emb[:, half:], emb[:, :half]], dim=-1)


def rope_3d(cfg: AnimaConfig, t: int, h: int, w: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """cos / sin `[t*h*w, head_dim]` of the 3-D RoPE over the patch grid: the head splits into t / h / w bands (44 / 42 / 42
    of 128) with NTK-scaled bases, each band repeated twice (rotate-half layout). Positions are not capped, so sides past
    the trained 1920 pixels extrapolate instead of failing."""
    hd = cfg.head_dim
    dim_h = hd // 6 * 2
    dim_w = dim_h
    dim_t = hd - dim_h - dim_w
    seq = torch.arange(max(t, h, w), device=device, dtype=torch.float32)

    def freqs(dim: int, scale: float) -> torch.Tensor:
        theta = 10000.0 * scale ** (dim / (dim - 2))
        rng = torch.arange(0, dim, 2, device=device, dtype=torch.float32)[: dim // 2] / dim
        return 1.0 / (theta ** rng)

    emb_h = torch.outer(seq[:h], freqs(dim_h, cfg.rope_scale[1]))[None, :, None, :].repeat(t, 1, w, 1)
    emb_w = torch.outer(seq[:w], freqs(dim_w, cfg.rope_scale[2]))[None, None, :, :].repeat(t, h, 1, 1)
    emb_t = torch.outer(seq[:t], freqs(dim_t, cfg.rope_scale[0]))[:, None, None, :].repeat(1, h, w, 1)
    f = torch.cat([emb_t, emb_h, emb_w] * 2, dim=-1).flatten(0, 2).float()
    return torch.cos(f), torch.sin(f)


def _rope_float(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE on `[B, S, H, D]` in float32 (diffusers' `apply_rotary_emb(use_real=True, unbind_dim=-2)`)."""
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    x1, x2 = x.unflatten(-1, (2, -1)).unbind(-2)
    rotated = torch.cat([-x2, x1], dim=-1)
    return (x.float() * c + rotated.float() * s).to(x.dtype)


class Attention(nn.Module):
    """Self or cross attention: q/k/v projections, per-head RMSNorm on q and k, optional RoPE, output projection."""

    def __init__(self, dim: int, context_dim: int, heads: int, head_dim: int, eps: float):
        super().__init__()
        inner = heads * head_dim
        self.heads, self.head_dim = heads, head_dim
        self.q_proj = nn.Linear(dim, inner, bias=False)
        self.k_proj = nn.Linear(context_dim, inner, bias=False)
        self.v_proj = nn.Linear(context_dim, inner, bias=False)
        self.q_norm = RMSNorm(head_dim, eps)
        self.k_norm = RMSNorm(head_dim, eps)
        self.output_proj = nn.Linear(inner, dim, bias=False)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None,
                rope: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        ctx = x if context is None else context
        q = self.q_norm(self.q_proj(x).unflatten(-1, (self.heads, self.head_dim)))
        k = self.k_norm(self.k_proj(ctx).unflatten(-1, (self.heads, self.head_dim)))
        v = self.v_proj(ctx).unflatten(-1, (self.heads, self.head_dim))
        if rope is not None:
            q, k = _rope_float(q, *rope), _rope_float(k, *rope)
        out = attention(q, k, v, layout="bshd").flatten(2, 3).type_as(q)
        return self.output_proj(out)


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.layer1 = nn.Linear(dim, hidden, bias=False)
        self.layer2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(F.gelu(self.layer1(x)))


def _modulation(dim: int, lora: int, parts: int) -> nn.Sequential:
    """AdaLN-LoRA: SiLU, down to `lora`, up to `parts * dim` (keys `.1.weight`, `.2.weight`)."""
    return nn.Sequential(nn.SiLU(), nn.Linear(dim, lora, bias=False), nn.Linear(lora, parts * dim, bias=False))


class Block(nn.Module):
    def __init__(self, cfg: AnimaConfig):
        super().__init__()
        d = cfg.dim
        self.self_attn = Attention(d, d, cfg.heads, cfg.head_dim, cfg.qk_eps)
        self.cross_attn = Attention(d, cfg.context_dim, cfg.heads, cfg.head_dim, cfg.qk_eps)
        self.mlp = MLP(d, cfg.mlp)
        self.adaln_modulation_self_attn = _modulation(d, cfg.adaln_lora, 3)
        self.adaln_modulation_cross_attn = _modulation(d, cfg.adaln_lora, 3)
        self.adaln_modulation_mlp = _modulation(d, cfg.adaln_lora, 3)
        self.norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)

    def _mod(self, mod: nn.Module, x: torch.Tensor, emb: torch.Tensor, temb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shift, scale, gate = (mod(emb) + temb).chunk(3, dim=-1)
        return self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1), gate.unsqueeze(1)

    def forward(self, x: torch.Tensor, emb: torch.Tensor, temb: torch.Tensor, context: torch.Tensor,
                rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        h, gate = self._mod(self.adaln_modulation_self_attn, x, emb, temb)
        x = x + gate * self.self_attn(h, rope=rope)
        h, gate = self._mod(self.adaln_modulation_cross_attn, x, emb, temb)
        x = x + gate * self.cross_attn(h, context)
        h, gate = self._mod(self.adaln_modulation_mlp, x, emb, temb)
        return x + gate * self.mlp(h)


class FinalLayer(nn.Module):
    def __init__(self, cfg: AnimaConfig):
        super().__init__()
        d = cfg.dim
        self.adaln_modulation = _modulation(d, cfg.adaln_lora, 2)
        self.linear = nn.Linear(d, math.prod(cfg.patch) * cfg.out_channels, bias=False)
        self.norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.dim = d

    def forward(self, x: torch.Tensor, emb: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        shift, scale = (self.adaln_modulation(emb) + temb[..., : 2 * self.dim]).chunk(2, dim=-1)
        return self.linear(self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1))


class _TimeMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim, bias=False)
        self.linear_2 = nn.Linear(dim, 3 * dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class _PatchEmbed(nn.Module):
    def __init__(self, features: int, dim: int):
        super().__init__()
        self.proj = nn.Sequential(nn.Identity(), nn.Linear(features, dim, bias=False))  # key proj.1.weight


# --- LLM adapter -------------------------------------------------------------------------------------------------


def _rope_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE on `[B, S, H, D]` in the input dtype (cos / sin `[S, D]`, already cast)."""
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return x * c + torch.cat((-x2, x1), dim=-1) * s


def _rope_1d(n: int, head_dim: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.int64, device=device).float() / head_dim))
    f = torch.outer(torch.arange(n, device=device).float(), inv)
    emb = torch.cat((f, f), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


class AdapterAttention(nn.Module):
    def __init__(self, dim: int, context_dim: int, heads: int):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_proj = nn.Linear(context_dim, dim, bias=False)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.v_proj = nn.Linear(context_dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, context: torch.Tensor, rope_q, rope_k, mask: torch.Tensor | None) -> torch.Tensor:
        q = self.q_norm(self.q_proj(x).unflatten(-1, (self.heads, self.head_dim)))
        k = self.k_norm(self.k_proj(context).unflatten(-1, (self.heads, self.head_dim)))
        v = self.v_proj(context).unflatten(-1, (self.heads, self.head_dim))
        q, k = _rope_half(q, *rope_q), _rope_half(k, *rope_k)
        return self.o_proj(attention(q, k, v, mask=mask, layout="bshd").flatten(2, 3))


class AdapterBlock(nn.Module):
    def __init__(self, cfg: AdapterConfig):
        super().__init__()
        d = cfg.dim
        self.self_attention = cfg.self_attention
        if cfg.self_attention:
            self.norm_self_attn = nn.RMSNorm(d, eps=1e-6)
            self.self_attn = AdapterAttention(d, d, cfg.heads)
        self.norm_cross_attn = nn.RMSNorm(d, eps=1e-6)
        self.cross_attn = AdapterAttention(d, cfg.source_dim, cfg.heads)
        self.norm_mlp = nn.RMSNorm(d, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(d, cfg.mlp), nn.GELU(), nn.Linear(cfg.mlp, d))

    def forward(self, x, source, rope_t, rope_s, target_mask, source_mask):
        if self.self_attention:
            h = self.norm_self_attn(x)
            x = x + self.self_attn(h, h, rope_t, rope_t, target_mask)
        x = x + self.cross_attn(self.norm_cross_attn(x), source, rope_t, rope_s, source_mask)
        return x + self.mlp(self.norm_mlp(x))


def _key_mask(mask: torch.Tensor | None) -> torch.Tensor | None:
    """`[B, S]` (1 = token) -> a boolean key mask `[B, 1, 1, S]`; None when every token counts."""
    if mask is None:
        return None
    mask = mask.to(torch.bool)
    return None if bool(mask.all()) else mask[:, None, None, :]


class LLMAdapter(nn.Module):
    """T5 token ids (learned queries) x Qwen3 hidden states -> the DiT's text context, zero padded to `min_length`."""

    def __init__(self, cfg: AdapterConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.dim)
        self.blocks = nn.ModuleList(AdapterBlock(cfg) for _ in range(cfg.layers))
        self.out_proj = nn.Linear(cfg.dim, cfg.dim)
        self.norm = nn.RMSNorm(cfg.dim, eps=1e-6)

    def forward(self, source: torch.Tensor, ids: torch.Tensor, target_mask: torch.Tensor | None = None,
                source_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.embed(ids).to(source.dtype)
        hd = self.cfg.dim // self.cfg.heads
        rope_t = _rope_1d(h.shape[1], hd, h.device, h.dtype)
        rope_s = _rope_1d(source.shape[1], hd, h.device, h.dtype)
        tmask, smask = _key_mask(target_mask), _key_mask(source_mask)
        for block in self.blocks:
            h = block(h, source, rope_t, rope_s, tmask, smask)
        h = self.norm(self.out_proj(h))
        if target_mask is not None:
            h = h * target_mask.to(h)[..., None]
        if h.shape[1] < self.cfg.min_length:
            h = F.pad(h, (0, 0, 0, self.cfg.min_length - h.shape[1]))
        return h


# --- the DiT -----------------------------------------------------------------------------------------------------


class AnimaDiT(nn.Module):
    """Velocity prediction for a flow latent at model time t = sigma: `forward(x [B, C, h, w] or [B, C, T, h, w], t [B],
    context [B, L, 1024])`."""

    def __init__(self, cfg: AnimaConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        features = (cfg.in_channels + (1 if cfg.padding_mask else 0)) * math.prod(cfg.patch)
        self.x_embedder = _PatchEmbed(features, d)
        self.t_embedder = nn.Sequential(nn.Identity(), _TimeMLP(d))  # key t_embedder.1.*
        self.t_embedding_norm = RMSNorm(d, 1e-6)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.final_layer = FinalLayer(cfg)
        if cfg.adapter is not None:
            self.llm_adapter = LLMAdapter(cfg.adapter)

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor, *, patch_ctx: PatchContext | None = None) -> torch.Tensor:
        image = x.dim() == 4
        if image:
            x = x.unsqueeze(2)
        b, c, frames, height, width = x.shape
        pt, ph, pw = self.cfg.patch
        gt, gh, gw = frames // pt, height // ph, width // pw
        if self.cfg.padding_mask:
            x = torch.cat([x, x.new_zeros(b, 1, frames, height, width)], dim=1)
        tokens = x.reshape(b, x.shape[1], gt, pt, gh, ph, gw, pw).permute(0, 2, 4, 6, 1, 3, 5, 7).flatten(4, 7)
        h = self.x_embedder.proj(tokens).flatten(1, 3)
        rope = rope_3d(self.cfg, gt, gh, gw, h.device)
        feats = timestep_features(t, self.cfg.dim).type_as(h)
        if feats.shape[0] == 1 and b > 1:
            feats = feats.expand(b, -1)
        temb = self.t_embedder(feats)
        emb = self.t_embedding_norm(feats)
        context = context.to(h.dtype)
        ctx = patch_ctx or PatchContext()
        ctx.extras.setdefault("grid", (gt, gh, gw))
        h = point(PRE_BLOCKS, h, ctx)
        h = run_blocks(BLOCKS, h, ctx, self.blocks, lambda block, hid, _i: block(hid, emb, temb, context, rope))
        out = self.final_layer(h, emb, temb)
        out = out.unflatten(2, (ph, pw, pt, -1)).unflatten(1, (gt, gh, gw))
        out = out.permute(0, 7, 1, 6, 2, 4, 3, 5).flatten(6, 7).flatten(4, 5).flatten(2, 3)
        return out[:, :, 0] if image else out
