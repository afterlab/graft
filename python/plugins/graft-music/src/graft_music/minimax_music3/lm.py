"""The MiniMax Music 3 language models: the global LLM (Qwen3-8B layout; one semantic code per frame) and the local
LLM (the RVQ depth decoder: seven residual codes per frame), on the names of the single-file text encoder.

Canonical names are the pruned text encoder file's (fused `qkv_proj` and `gate_up_proj`, text and audio embedding
tables apart, a head over audio_end + the 16,384 semantic codes only), so its quantised linears load as they are. The
full text encoder file (separate projections, the 200,000-row embedding and head) and the diffusers
`language_model` + `rvq_depth_decoder` names are converted to them (`convert`).

Ported from diffusers `MiniMaxMusic3RVQDepthDecoder` and the Qwen3 decoder it runs with (Apache-2.0;
configs/minimax_music3/SOURCE.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention
from graft_music.minimax_music3 import protocol as p


@dataclass(frozen=True)
class Config:
    hidden: int = 4096
    layers: int = 36
    heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    intermediate: int = 12288
    text_vocab: int = p.CODE_OFFSET
    codes: int = p.SEMANTIC_CODES
    depth_layers: int = 4
    depth_heads: int = 16
    depth_intermediate: int = 6144
    codebooks: int = 8
    code_vocab: int = 1024
    depth_positions: int = 16  # the local LLM's heads are 256 wide (16 at hidden 4096); the files do not say
    rms_eps: float = 1e-6
    rope_theta: float = 1_000_000.0

    @classmethod
    def from_shapes(cls, s: dict[str, tuple[int, ...]]) -> Config:
        """From canonical shapes (`convert`ed names)."""
        layers = 1 + max(int(k.split(".")[2]) for k in s if k.startswith("model.layers."))
        depth = 1 + max(int(k.split(".")[3]) for k in s if k.startswith("model.audio_decoder.layers."))
        head_dim = s["model.layers.0.self_attn.q_norm.weight"][0]
        hidden = s["model.norm.weight"][0]
        qkv = s["model.layers.0.self_attn.qkv_proj.weight"][0]
        heads = s["model.layers.0.self_attn.o_proj.weight"][1] // head_dim
        kv_heads = (qkv - heads * head_dim) // (2 * head_dim)
        code_vocab = s["model.audio_decoder.audio_heads.0.weight"][0]
        heads_count = 1 + max(int(k.split(".")[3]) for k in s if k.startswith("model.audio_decoder.audio_heads."))
        return cls(hidden=hidden, layers=layers, heads=heads, kv_heads=kv_heads, head_dim=head_dim,
                   intermediate=s["model.layers.0.mlp.down_proj.weight"][1], text_vocab=s["model.embed_tokens_prefill.weight"][0],
                   codes=s["model.embed_tokens_audio.weight"][0], depth_layers=depth,
                   depth_heads=max(1, hidden // 256), depth_intermediate=s["model.audio_decoder.layers.0.mlp.down_proj.weight"][1],
                   codebooks=heads_count + 1, code_vocab=code_vocab, depth_positions=s["model.audio_decoder.pos_embedding.weight"][0])


class RMSNorm(nn.Module):
    """`hf`: the Qwen3 norm (normalise in float32, back to the input dtype, then scale); `diffusers`: diffusers' RMSNorm
    (scale in the weight's dtype when it is half precision)."""

    def __init__(self, dim: int, eps: float, kind: str = "hf"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps, self.kind = eps, kind

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        if self.kind == "hf":
            x = x.float()
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
            return self.weight * x.to(dtype)
        x = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        if self.weight.dtype in (torch.float16, torch.bfloat16):
            x = x.to(self.weight.dtype)
        return x * self.weight


def rope(positions: torch.Tensor, head_dim: int, theta: float, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64, device=positions.device).float() / head_dim))
    freqs = positions.float()[:, None] * inv[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class SelfAttention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = c.heads, c.kv_heads, c.head_dim
        self.qkv_proj = nn.Linear(c.hidden, (c.heads + 2 * c.kv_heads) * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.heads * c.head_dim, c.hidden, bias=False)
        self.q_norm = RMSNorm(c.head_dim, c.rms_eps)
        self.k_norm = RMSNorm(c.head_dim, c.rms_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache: KVCache | None, layer: int) -> torch.Tensor:
        b, s, _ = x.shape
        q, k, v = self.qkv_proj(x).split([self.heads * self.head_dim, self.kv_heads * self.head_dim, self.kv_heads * self.head_dim], -1)
        q = self.q_norm(q.view(b, s, self.heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(b, s, self.kv_heads, self.head_dim)).transpose(1, 2)
        v = v.view(b, s, self.kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = cos[None, None], sin[None, None]
        q, k = q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin
        start = 0
        if cache is not None:
            start = cache.length
            k, v = cache.append(layer, k, v)
        groups = self.heads // self.kv_heads
        if groups > 1:
            k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
        mask = None
        if start and s > 1:
            mask = torch.arange(start + s, device=x.device)[None, :] <= torch.arange(start, start + s, device=x.device)[:, None]
        out = attention(q, k, v, mask=mask, causal=start == 0 and s > 1)
        return self.o_proj(out.transpose(1, 2).reshape(b, s, -1))


class MLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden, 2 * intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class Layer(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.input_layernorm = RMSNorm(c.hidden, c.rms_eps)
        self.self_attn = SelfAttention(c)
        self.post_attention_layernorm = RMSNorm(c.hidden, c.rms_eps)
        self.mlp = MLP(c.hidden, c.intermediate)


class DepthAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        q, k, v = (t.view(b, s, self.heads, d // self.heads) for t in self.qkv_proj(x).chunk(3, dim=-1))
        out = attention(q, k, v, causal=True, layout="bshd")
        return self.o_proj(out.reshape(b, s, d).to(q.dtype))


class DepthLayer(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.input_layernorm = RMSNorm(c.hidden, 1e-6, "diffusers")
        self.self_attn = DepthAttention(c.hidden, c.depth_heads)
        self.post_attention_layernorm = RMSNorm(c.hidden, 1e-6, "diffusers")
        self.mlp = MLP(c.hidden, c.depth_intermediate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class DepthDecoder(nn.Module):
    """The local LLM: within a frame, the residual codes c1..c7 from the global hidden state and the semantic code."""

    def __init__(self, c: Config):
        super().__init__()
        self.projection = nn.Linear(c.hidden, c.hidden, bias=False)
        self.pos_embedding = nn.Embedding(c.depth_positions, c.hidden)
        self.layers = nn.ModuleList(DepthLayer(c) for _ in range(c.depth_layers))
        self.norm = RMSNorm(c.hidden, 1e-6, "diffusers")
        self.audio_heads = nn.ModuleList(nn.Linear(c.hidden, c.code_vocab, bias=False) for _ in range(c.codebooks - 1))

    def forward(self, embeds: torch.Tensor) -> torch.Tensor:
        x = embeds + self.pos_embedding(torch.arange(embeds.shape[1], device=embeds.device)).unsqueeze(0)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class Backbone(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.embed_tokens_prefill = nn.Embedding(c.text_vocab, c.hidden)
        self.embed_tokens_audio = nn.Embedding(c.codes, c.hidden)
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.layers))
        self.norm = RMSNorm(c.hidden, c.rms_eps)
        self.lm_head_pruned = nn.Linear(c.hidden, 1 + c.codes, bias=False)
        self.audio_decoder = DepthDecoder(c)
        self.audio_extra_embedding = nn.Embedding((c.codebooks - 1) * c.code_vocab, c.hidden)


class MusicLM(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.config = c
        self.model = Backbone(c)

    @property
    def device(self) -> torch.device:
        return self.model.norm.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.model.norm.weight.dtype

    def forward_embeds(self, x: torch.Tensor, cache: KVCache) -> torch.Tensor:
        """The global LLM on `x` `[B, S, hidden]` appended after what `cache` holds; the last position's normed hidden state."""
        c = self.config
        start, s = cache.length, x.shape[1]
        cos, sin = rope(torch.arange(start, start + s, device=x.device), c.head_dim, c.rope_theta, x.dtype)
        for i, layer in enumerate(self.model.layers):
            x = x + layer.self_attn(layer.input_layernorm(x), cos, sin, cache, i)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.model.norm(x[:, -1:])[:, -1]

    def semantic_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """`[B, 1 + codes]`: column 0 audio_end, column 1 + c semantic code c."""
        return self.model.lm_head_pruned(hidden).float()

    def embed_code(self, code: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens_audio(code)

    def embed_frame(self, codes: torch.Tensor) -> torch.Tensor:
        """A frame's codes `[B, codebooks]` -> its feedback embedding `[B, 1, hidden]` (semantic + residual, scaled)."""
        c = self.config
        embeds = self.embed_code(codes[:, :1])
        offsets = (torch.arange(c.codebooks - 1, device=codes.device) * c.code_vocab).unsqueeze(0)
        extra = self.model.audio_extra_embedding(codes[:, 1:] + offsets).sum(dim=1, keepdim=True)
        return (embeds + extra.to(embeds.dtype)) * c.codebooks ** -0.5


class KVCache:
    """Append-only keys and values of the conditional and unconditional rows, allocated once."""

    def __init__(self, model: MusicLM, batch: int, capacity: int):
        c = model.config
        shape = (batch, c.kv_heads, capacity, c.head_dim)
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


def cache_bytes(c: Config, dtype_size: int, tokens: int, batch: int = 2) -> int:
    return 2 * c.layers * batch * c.kv_heads * c.head_dim * dtype_size * tokens


# ---- layouts ---------------------------------------------------------------------------------------------------

CANONICAL_MARK = "model.lm_head_pruned.weight"
SKIP = ("tokenizer_json",)


def layout(keys) -> str:
    keys = set(keys)
    if CANONICAL_MARK in keys:
        return "pruned"
    if "model.lm_head.weight" in keys and "model.audio_decoder.projection.weight" in keys:
        return "full"
    if "lm_head.weight" in keys and "rvq_depth_decoder.projection.weight" in keys:
        return "diffusers"
    return "unknown"


def _cat(state: dict[str, Any], names: list[str]) -> torch.Tensor:
    parts = [state.pop(n) for n in names]
    if not all(isinstance(t, torch.Tensor) and t.is_floating_point() for t in parts):
        raise ValueError(f"{names[0]}: quantised separate projections cannot be fused; use the pruned file")
    return torch.cat(parts, dim=0)


def _fuse_layers(state: dict[str, Any], prefix: str, attn: str, q: str, k: str, v: str, o: str, mlp: str) -> dict[str, Any]:
    out = {}
    idx = sorted({int(n[len(prefix):].split(".")[0]) for n in state if n.startswith(prefix)})
    for i in idx:
        base = f"{prefix}{i}."
        out[f"{base}self_attn.qkv_proj.weight"] = _cat(state, [f"{base}{attn}{q}.weight", f"{base}{attn}{k}.weight", f"{base}{attn}{v}.weight"])
        out[f"{base}self_attn.o_proj.weight"] = state.pop(f"{base}{attn}{o}.weight")
        out[f"{base}mlp.gate_up_proj.weight"] = _cat(state, [f"{base}{mlp}gate_proj.weight", f"{base}{mlp}up_proj.weight"])
        out[f"{base}mlp.down_proj.weight"] = state.pop(f"{base}{mlp}down_proj.weight")
    return out


def convert(state: dict[str, Any]) -> dict[str, Any]:
    """Any known text encoder layout -> canonical names (consumes `state`)."""
    kind = layout(state)
    for key in SKIP:
        state.pop(key, None)
    if kind == "pruned":
        return state
    if kind == "unknown":
        raise ValueError("not a MiniMax Music 3 text encoder (no audio decoder or pruned head)")
    if kind == "diffusers":
        renamed = {}
        for key in list(state):
            if key.startswith("rvq_depth_decoder."):
                rest = key[len("rvq_depth_decoder."):]
                if rest == "audio_embeddings.weight":
                    renamed["model.audio_extra_embedding.weight"] = state.pop(key)
                else:
                    renamed["model.audio_decoder." + rest] = state.pop(key)
            elif key == "lm_head.weight":
                renamed["model.lm_head.weight"] = state.pop(key)
        state.update(renamed)
        depth = _fuse_layers(state, "model.audio_decoder.layers.", "attn.", "to_q", "to_k", "to_v", "to_out", "")
    else:
        depth = _fuse_layers(state, "model.audio_decoder.layers.", "self_attn.", "q_proj", "k_proj", "v_proj", "o_proj", "mlp.")
    main = _fuse_layers(state, "model.layers.", "self_attn.", "q_proj", "k_proj", "v_proj", "o_proj", "mlp.")
    embed, head = state.pop("model.embed_tokens.weight"), state.pop("model.lm_head.weight")
    codes = p.SEMANTIC_CODES
    state["model.embed_tokens_prefill.weight"] = embed[:p.CODE_OFFSET].clone()
    state["model.embed_tokens_audio.weight"] = embed[p.CODE_OFFSET:p.CODE_OFFSET + codes].clone()
    state["model.lm_head_pruned.weight"] = torch.cat((head[p.AUDIO_END:p.AUDIO_END + 1], head[p.CODE_OFFSET:p.CODE_OFFSET + codes]), 0)
    del embed, head
    state.update(main)
    state.update(depth)
    return state


def canonical_shapes(shapes: dict[str, tuple[int, ...]]) -> dict[str, tuple[int, ...]]:
    """The canonical shapes of a header in any known layout (for dry loads and sizing, without reading tensors)."""
    fake = {k: torch.empty(v, device="meta") for k, v in shapes.items() if not k.endswith(("weight_scale", "comfy_quant", "input_scale"))}
    if layout(fake) == "pruned":
        return {k: tuple(v.shape) for k, v in fake.items() if k not in SKIP}
    return {k: tuple(v.shape) for k, v in convert(fake).items()}
