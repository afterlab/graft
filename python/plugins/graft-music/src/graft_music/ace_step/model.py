"""ACE-Step 1.5 networks: the DiT decoder, the condition encoder (text projector, lyric and timbre encoders), the
5 Hz audio tokenizer and detokenizer, in the published key layout (`decoder.*`, `encoder.*`, `tokenizer.*`,
`detokenizer.*`, `null_condition_emb`; the ACE-Music and the Comfy-Org single files share it).

Ported from ACE-Step 1.5 (`acestep/models/*/modeling_acestep_v15_*.py`, MIT / Apache-2.0, see configs/SOURCE.md).
Differences from upstream, none of which changes a number: plain torch modules instead of the transformers
pretrained-model scaffolding; the Qwen3 norm, MLP and rotary pieces written out (same maths); attention through
Graft's call site; the cross-attention keys and values computed once per sampling run instead of through a cache
object; the residual FSQ from vector-quantize-pytorch 1.27 (MIT; the version upstream locks) reduced to the one
quantizer the files use.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field, replace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.toolkit.attention import attention as _attention

_ATTN_ARGS = set(inspect.signature(_attention).parameters)


@dataclass
class AceConfig:
    """The fields of the upstream `config.json` the networks read (defaults: the 2B turbo / base / sft DiT)."""

    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    sliding_window: int | None = 128
    layer_types: list[str] = field(default_factory=list)
    text_hidden_dim: int = 1024
    num_lyric_encoder_hidden_layers: int = 8
    num_timbre_encoder_hidden_layers: int = 4
    num_attention_pooler_hidden_layers: int = 2
    timbre_hidden_dim: int = 64
    audio_acoustic_hidden_dim: int = 64
    in_channels: int = 192
    patch_size: int = 2
    pool_window_size: int = 5
    fsq_dim: int = 2048
    fsq_input_levels: tuple[int, ...] = (8, 8, 8, 5, 5, 5)
    encoder_hidden_size: int | None = None
    encoder_intermediate_size: int | None = None
    encoder_num_attention_heads: int | None = None
    encoder_num_key_value_heads: int | None = None

    def __post_init__(self) -> None:
        if not self.layer_types:
            self.layer_types = ["sliding_attention" if (i + 1) % 2 else "full_attention" for i in range(self.num_hidden_layers)]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AceConfig":
        names = set(cls.__dataclass_fields__)
        kw = {k: v for k, v in d.items() if k in names and v is not None}
        if "fsq_input_levels" in kw:
            kw["fsq_input_levels"] = tuple(kw["fsq_input_levels"])
        if d.get("use_sliding_window") is False:
            kw["sliding_window"] = None
        return cls(**kw)

    def encoder(self) -> "AceConfig":
        """The condition encoder's and tokenizers' width (the XL DiT is 2560 wide over a 2048-wide encoder)."""
        if not self.encoder_hidden_size or self.encoder_hidden_size == self.hidden_size:
            return self
        return replace(self, hidden_size=self.encoder_hidden_size,
                       intermediate_size=self.encoder_intermediate_size or self.intermediate_size,
                       num_attention_heads=self.encoder_num_attention_heads or self.num_attention_heads,
                       num_key_value_heads=self.encoder_num_key_value_heads or self.num_key_value_heads)


def additive_mask(length: int, dtype: torch.dtype, device: torch.device, *, padding: torch.Tensor | None = None,
                  window: int | None = None) -> torch.Tensor:
    """Bidirectional additive mask `[B|1, 1, L, L]` (0 keep, dtype minimum drop): an optional sliding window
    (|i - j| <= window) and key padding (`padding` `[B, L]`, 1 valid), as upstream's `create_4d_mask`."""
    keep = torch.ones(length, length, dtype=torch.bool, device=device)
    if window is not None:
        i = torch.arange(length, device=device)
        keep = (i[:, None] - i[None, :]).abs() <= window
    keep = keep[None, None]
    if padding is not None:
        keep = keep & padding.view(padding.shape[0], 1, 1, length).to(torch.bool)
    out = torch.full(keep.shape, torch.finfo(dtype).min, dtype=dtype, device=device)
    return out.masked_fill_(keep, 0.0)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dt)


class MLP(nn.Module):
    def __init__(self, dim: int, inner: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, inner, bias=False)
        self.up_proj = nn.Linear(dim, inner, bias=False)
        self.down_proj = nn.Linear(inner, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def rope(length: int, head_dim: int, theta: float, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Default (unscaled) rotary tables `[1, L, D]` for positions 0..L-1, computed in float32 like transformers."""
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64, device=device).float() / head_dim))
    pos = torch.arange(length, device=device, dtype=torch.float32)
    freqs = pos[:, None] * inv[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)[None]
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


class Attention(nn.Module):
    """Multi-head attention with per-head RMS-normed queries and keys; self-attention takes rotary positions,
    cross-attention attends to the condition sequence (its keys and values may be passed in precomputed)."""

    def __init__(self, cfg: AceConfig, layer: int, *, cross: bool = False) -> None:
        super().__init__()
        d, hd = cfg.hidden_size, cfg.head_dim
        self.heads, self.kv_heads, self.head_dim, self.cross = cfg.num_attention_heads, cfg.num_key_value_heads, hd, cross
        self.q_proj = nn.Linear(d, self.heads * hd, bias=False)
        self.k_proj = nn.Linear(d, self.kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(d, self.kv_heads * hd, bias=False)
        self.o_proj = nn.Linear(self.heads * hd, d, bias=False)
        self.q_norm = RMSNorm(hd, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(hd, cfg.rms_norm_eps)
        self.layer_type = cfg.layer_types[layer]

    def kv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, _ = x.shape
        k = self.k_norm(self.k_proj(x).view(b, n, -1, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(b, n, -1, self.head_dim).transpose(1, 2)
        return k, v

    def forward(self, x: torch.Tensor, *, mask: torch.Tensor | None = None, pos: tuple[torch.Tensor, torch.Tensor] | None = None,
                kv: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        b, n, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, n, -1, self.head_dim)).transpose(1, 2)
        if kv is None:
            k, v = self.kv(x)
            if pos is not None:
                q, k = _apply_rope(q, k, *pos)
        else:
            k, v = kv
        rep = self.heads // self.kv_heads
        if rep > 1:
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        extra = {"exact": True} if "exact" in _ATTN_ARGS else {}
        out = _attention(q, k, v, mask=mask, **extra)
        return self.o_proj(out.transpose(1, 2).reshape(b, n, -1))


class EncoderLayer(nn.Module):
    def __init__(self, cfg: AceConfig, layer: int) -> None:
        super().__init__()
        self.self_attn = Attention(cfg, layer)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg.hidden_size, cfg.intermediate_size)
        self.layer_type = cfg.layer_types[layer]

    def forward(self, x: torch.Tensor, pos, masks: dict[str, torch.Tensor | None]) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), mask=masks[self.layer_type], pos=pos)
        return x + self.mlp(self.post_attention_layernorm(x))


class _Stack(nn.Module):
    """Shared body of the lyric / timbre encoders, the attention pooler and the detokenizer."""

    def __init__(self, cfg: AceConfig, layers: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.layers = nn.ModuleList([EncoderLayer(cfg, i) for i in range(layers)])

    def run(self, x: torch.Tensor, padding: torch.Tensor | None = None) -> torch.Tensor:
        n = x.shape[1]
        masks = {"full_attention": additive_mask(n, x.dtype, x.device, padding=padding),
                 "sliding_attention": additive_mask(n, x.dtype, x.device, padding=padding, window=self.cfg.sliding_window)
                 if self.cfg.sliding_window is not None else None}
        pos = rope(n, self.cfg.head_dim, self.cfg.rope_theta, x.device, x.dtype)
        for layer in self.layers[: self.cfg.num_hidden_layers]:
            x = layer(x, pos, masks)
        return self.norm(x)


class LyricEncoder(_Stack):
    def __init__(self, cfg: AceConfig) -> None:
        super().__init__(cfg, cfg.num_lyric_encoder_hidden_layers)
        self.embed_tokens = nn.Linear(cfg.text_hidden_dim, cfg.hidden_size)

    def forward(self, embeds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.run(self.embed_tokens(embeds), padding=mask)


class TimbreEncoder(_Stack):
    def __init__(self, cfg: AceConfig) -> None:
        super().__init__(cfg, cfg.num_timbre_encoder_hidden_layers)
        self.embed_tokens = nn.Linear(cfg.timbre_hidden_dim, cfg.hidden_size)
        self.special_token = nn.Parameter(torch.zeros(1, 1, cfg.hidden_size))  # in the files; upstream no longer prepends it

    def forward(self, packed: torch.Tensor, order: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reference latents `[N, T, 64]` with the batch item of each in `order` `[N]` -> per-item embeddings
        `[B, max refs, D]` and their mask (the first frame's output, as upstream)."""
        h = self.run(self.embed_tokens(packed))[:, 0, :]
        b = int(order.max().item()) + 1
        counts = torch.bincount(order, minlength=b)
        width = int(counts.max().item())
        out = h.new_zeros(b, width, h.shape[-1])
        mask = torch.zeros(b, width, dtype=torch.long, device=h.device)
        slot = [0] * b
        for i, item in enumerate(order.tolist()):
            out[item, slot[item]] = h[i]
            mask[item, slot[item]] = 1
            slot[item] += 1
        return out, mask


def pack_sequences(h1: torch.Tensor, h2: torch.Tensor, m1: torch.Tensor, m2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenate two masked sequences with the valid tokens first (a stable sort on the mask), as upstream."""
    h, m = torch.cat([h1, h2], dim=1), torch.cat([m1, m2], dim=1)
    b, n, d = h.shape
    idx = m.argsort(dim=1, descending=True, stable=True)
    h = torch.gather(h, 1, idx.unsqueeze(-1).expand(b, n, d))
    lengths = m.sum(dim=1)
    return h, torch.arange(n, device=h.device).unsqueeze(0) < lengths.unsqueeze(1)


class ConditionEncoder(nn.Module):
    def __init__(self, cfg: AceConfig) -> None:
        super().__init__()
        self.text_projector = nn.Linear(cfg.text_hidden_dim, cfg.hidden_size, bias=False)
        self.lyric_encoder = LyricEncoder(cfg)
        self.timbre_encoder = TimbreEncoder(cfg)

    def forward(self, text: torch.Tensor, text_mask: torch.Tensor, lyric: torch.Tensor, lyric_mask: torch.Tensor,
                refer: torch.Tensor, refer_order: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        text = self.text_projector(text)
        lyric = self.lyric_encoder(lyric, lyric_mask)
        timbre, timbre_mask = self.timbre_encoder(refer, refer_order)
        h, m = pack_sequences(lyric, timbre, lyric_mask, timbre_mask)
        return pack_sequences(h, text, m, text_mask)


class FSQ(nn.Module):
    """Residual finite scalar quantiser with one quantiser (vector-quantize-pytorch 1.27 `ResidualFSQ` with its
    defaults: symmetry-preserving levels, input soft-clamped to 1 + 1/(L-1), hard clamp in the bound)."""

    def __init__(self, dim: int, levels: tuple[int, ...]) -> None:
        super().__init__()
        self.levels = tuple(int(x) for x in levels)
        self.project_in = nn.Linear(dim, len(levels))
        self.project_out = nn.Linear(len(levels), dim)
        basis = [1]
        for lv in self.levels[:-1]:
            basis.append(basis[-1] * lv)
        self.register_buffer("basis", torch.tensor(basis, dtype=torch.int64), persistent=False)
        self.register_buffer("lv", torch.tensor(self.levels, dtype=torch.int64), persistent=False)

    @property
    def size(self) -> int:
        return math.prod(self.levels)

    def quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Features `[..., dim]` -> (quantised features `[..., dim]`, indices `[..., 1]`)."""
        z = self.project_in(x).float()
        lv = self.lv.to(z.device).float()
        clamp = 1 + 1 / (lv - 1)
        z = (z / clamp).tanh() * clamp
        level = torch.floor((lv - 1) * (z.clamp(-1.0, 1.0) + 1) / 2.0 + 0.5)
        codes = level * (2.0 / (lv - 1)) - 1.0
        idx = (level.round().to(torch.int64) * self.basis.to(z.device)).sum(-1, keepdim=True)
        return self.project_out(codes.to(x.dtype)), idx

    def codes(self, indices: torch.Tensor) -> torch.Tensor:
        """Indices `[...]` -> codes `[..., levels]` in -1..1."""
        lv = self.lv.to(indices.device)
        level = (indices.unsqueeze(-1) // self.basis.to(indices.device)) % lv
        return level.float() * (2.0 / (lv.float() - 1)) - 1.0

    def output_from_indices(self, indices: torch.Tensor) -> torch.Tensor:
        w = self.project_out.weight
        return self.project_out(self.codes(indices).to(w.dtype))


class AttentionPooler(_Stack):
    def __init__(self, cfg: AceConfig) -> None:
        super().__init__(cfg, cfg.num_attention_pooler_hidden_layers)
        self.embed_tokens = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.special_token = nn.Parameter(torch.zeros(1, 1, cfg.hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, p, d = x.shape
        x = torch.cat([self.special_token.expand(b, t, 1, -1), self.embed_tokens(x)], dim=2).reshape(b * t, p + 1, d)
        return self.run(x)[:, 0, :].reshape(b, t, d)


class AudioTokenizer(nn.Module):
    def __init__(self, cfg: AceConfig) -> None:
        super().__init__()
        self.audio_acoustic_proj = nn.Linear(cfg.audio_acoustic_hidden_dim, cfg.hidden_size)
        self.attention_pooler = AttentionPooler(cfg)
        self.quantizer = FSQ(cfg.fsq_dim, cfg.fsq_input_levels)
        self.pool = cfg.pool_window_size

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Latents `[B, T*5, 64]` (25 Hz) -> 5 Hz quantised features `[B, T, D]` and code indices `[B, T, 1]`."""
        b, n, c = x.shape
        x = self.audio_acoustic_proj(x.reshape(b, n // self.pool, self.pool, c))
        return self.quantizer.quantize(self.attention_pooler(x))


class AudioTokenDetokenizer(_Stack):
    def __init__(self, cfg: AceConfig) -> None:
        super().__init__(cfg, cfg.num_attention_pooler_hidden_layers)
        self.embed_tokens = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.special_tokens = nn.Parameter(torch.zeros(1, cfg.pool_window_size, cfg.hidden_size))
        self.proj_out = nn.Linear(cfg.hidden_size, cfg.audio_acoustic_hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """5 Hz features `[B, T, D]` -> 25 Hz latent hints `[B, T*5, 64]`."""
        b, t, d = x.shape
        p = self.special_tokens.shape[1]
        x = self.embed_tokens(x).unsqueeze(2).repeat(1, 1, p, 1) + self.special_tokens.expand(b, t, -1, -1)
        x = self.proj_out(self.run(x.reshape(b * t, p, d)))
        return x.reshape(b, t * p, -1)


class TimestepEmbedding(nn.Module):
    def __init__(self, inner: int, freq_dim: int = 256, scale: float = 1000.0) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(freq_dim, inner)
        self.linear_2 = nn.Linear(inner, inner)
        self.time_proj = nn.Linear(inner, inner * 6)
        self.freq_dim, self.scale = freq_dim, scale

    def forward(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = t * self.scale  # in the model dtype, as upstream
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        temb = self.linear_2(F.silu(self.linear_1(emb.to(t.dtype))))
        return temb, self.time_proj(F.silu(temb)).unflatten(1, (6, -1))


@dataclass
class CrossKV:
    """The embedded condition and, once each layer ran, its cross-attention keys and values (fixed over a sampling run)."""

    condition: torch.Tensor
    kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)


class DiTLayer(nn.Module):
    def __init__(self, cfg: AceConfig, layer: int) -> None:
        super().__init__()
        d = cfg.hidden_size
        self.self_attn_norm = RMSNorm(d, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, layer)
        self.cross_attn_norm = RMSNorm(d, cfg.rms_norm_eps)
        self.cross_attn = Attention(cfg, layer, cross=True)
        self.mlp_norm = RMSNorm(d, cfg.rms_norm_eps)
        self.mlp = MLP(d, cfg.intermediate_size)
        self.scale_shift_table = nn.Parameter(torch.zeros(1, 6, d))
        self.layer_type, self.index = cfg.layer_types[layer], layer

    def forward(self, x, pos, temb, masks, cross: CrossKV) -> torch.Tensor:
        shift, scale, gate, c_shift, c_scale, c_gate = (self.scale_shift_table + temb).chunk(6, dim=1)
        h = (self.self_attn_norm(x) * (1 + scale) + shift).type_as(x)
        x = (x + self.self_attn(h, mask=masks[self.layer_type], pos=pos) * gate).type_as(x)
        if self.index not in cross.kv:  # once per condition, here: a streamed layer has its weights only during its own call
            cross.kv[self.index] = self.cross_attn.kv(cross.condition)
        x = x + self.cross_attn(self.cross_attn_norm(x).type_as(x), kv=cross.kv[self.index])
        h = (self.mlp_norm(x) * (1 + c_scale) + c_shift).type_as(x)
        return (x + self.mlp(h) * c_gate).type_as(x)


class DiT(nn.Module):
    def __init__(self, cfg: AceConfig, condition_dim: int) -> None:
        super().__init__()
        d = cfg.hidden_size
        self.cfg = cfg
        self.layers = nn.ModuleList([DiTLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.proj_in = nn.Sequential(nn.Identity(), nn.Conv1d(cfg.in_channels, d, cfg.patch_size, stride=cfg.patch_size))
        self.time_embed = TimestepEmbedding(d)
        self.time_embed_r = TimestepEmbedding(d)
        self.condition_embedder = nn.Linear(condition_dim, d)
        self.norm_out = RMSNorm(d, cfg.rms_norm_eps)
        self.proj_out = nn.Sequential(nn.Identity(), nn.ConvTranspose1d(d, cfg.audio_acoustic_hidden_dim, cfg.patch_size, stride=cfg.patch_size))
        self.scale_shift_table = nn.Parameter(torch.zeros(1, 2, d))

    def cross_kv(self, condition: torch.Tensor) -> CrossKV:
        """What the cross-attentions read, for every call with this condition."""
        return CrossKV(self.condition_embedder(condition))

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor, kv: CrossKV) -> torch.Tensor:
        """Noisy latents `[B, T, 64]`, flow time `[B]`, context (source latents and chunk mask) `[B, T, 128]` ->
        velocity `[B, T, 64]`."""
        temb_t, proj_t = self.time_embed(t)
        temb_r, proj_r = self.time_embed_r(t - t)
        temb, proj = temb_t + temb_r, proj_t + proj_r
        h = torch.cat([context, x], dim=-1)
        n = h.shape[1]
        pad = (-n) % self.cfg.patch_size
        if pad:
            h = F.pad(h, (0, 0, 0, pad))
        h = self.proj_in[1](h.transpose(1, 2)).transpose(1, 2)
        m = h.shape[1]
        masks = {"full_attention": None,
                 "sliding_attention": additive_mask(m, h.dtype, h.device, window=self.cfg.sliding_window)
                 if self.cfg.sliding_window is not None else None}
        pos = rope(m, self.cfg.head_dim, self.cfg.rope_theta, h.device, h.dtype)
        for layer in self.layers:
            h = layer(h, pos, proj, masks, kv)
        shift, scale = (self.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
        h = (self.norm_out(h) * (1 + scale) + shift).type_as(h)
        h = self.proj_out[1](h.transpose(1, 2)).transpose(1, 2)
        return h[:, :n, :]


class AceStep(nn.Module):
    """The whole DiT file: `decoder`, `encoder`, `tokenizer`, `detokenizer`, `null_condition_emb`."""

    def __init__(self, cfg: AceConfig) -> None:
        super().__init__()
        enc = cfg.encoder()
        self.cfg = cfg
        self.decoder = DiT(cfg, enc.hidden_size)
        self.encoder = ConditionEncoder(enc)
        self.tokenizer = AudioTokenizer(enc)
        self.detokenizer = AudioTokenDetokenizer(enc)
        self.null_condition_emb = nn.Parameter(torch.zeros(1, 1, enc.hidden_size))

    def tokenize(self, latents: torch.Tensor, silence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """25 Hz latents `[B, T, 64]` -> 5 Hz quantised features and indices (padded with silence to a multiple of 5)."""
        p = self.cfg.pool_window_size
        pad = (-latents.shape[1]) % p
        if pad:
            latents = torch.cat([latents, silence[:1, :pad].to(latents).repeat(latents.shape[0], 1, 1)], dim=1)
        return self.tokenizer(latents)

    def hints_from_codes(self, indices: torch.Tensor) -> torch.Tensor:
        """5 Hz code indices `[B, T]` -> 25 Hz latent hints `[B, T*5, 64]`."""
        q = self.tokenizer.quantizer.output_from_indices(indices)
        return self.detokenizer(q.to(self.null_condition_emb.dtype))
