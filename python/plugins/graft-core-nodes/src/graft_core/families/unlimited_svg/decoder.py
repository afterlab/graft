"""Language model of Unlimited-SVG: DeepSeek-V2 without MLA (`modeling_deepseekv2.py` of the release with `use_mla: false`, whose
attention is transformers' Llama attention): 12 layers of width 1280, 10 heads of 128 with rotary positions (theta 10,000), the first
layer a dense SwiGLU MLP (6,848), the others a mixture of 64 routed experts (896, top-6 by softmax score, greedy, weights not
renormalised) beside 2 shared ones; RMSNorm, an untied lm_head.

`UnlimitedSVG` is the whole network under the release's names (`model.*`, `lm_head`), DeepEncoder included, as a `text.generate.LLM`:
the core loop calls `step` with this family's KV cache, and the picture's embeddings replace the picture tokens of the prompt on the
first step (`reading`). The experts of a layer are held stacked (`mlp.experts.gate_proj` is `[64, 896, 1280]`); the loader stacks the
file's `experts.N.*` tensors. On a GPU the network computes in bf16 under autocast, as the release does (`torch.autocast` around
`generate`), so the same operations run in the same precision (the MoE gate's scores too); on the processor in float32.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from graft import module_device
from torch import nn

from graft_core.families.unlimited_svg import encoder as E
from graft_core.text.generate import LLM


@dataclass(frozen=True)
class DecoderConfig:
    vocab: int = 129280
    hidden: int = 1280
    layers: int = 12
    heads: int = 10
    kv_heads: int = 10
    head_dim: int = 128
    dense: int = 6848  # the dense layers' MLP
    moe: int = 896  # one expert's MLP
    experts: int = 64
    top_k: int = 6
    shared: int = 2
    first_dense: int = 1  # first_k_dense_replace
    moe_every: int = 1  # moe_layer_freq
    rope_theta: float = 10000.0
    eps: float = 1e-6
    scaling: float = 1.0  # routed_scaling_factor
    norm_topk: bool = False

    def is_moe(self, layer: int) -> bool:
        return self.experts > 0 and layer >= self.first_dense and layer % self.moe_every == 0


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rotary(positions: torch.Tensor, dim: int, theta: float, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin `[n, dim]` of Llama's default rotary embedding, made in float32 outside autocast and then cast."""
    with torch.autocast(positions.device.type if positions.device.type in ("cuda", "cpu") else "cpu", enabled=False):
        inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.int64, device=positions.device).float() / dim))
        freqs = positions.float()[:, None] * inv[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


GROW = 2048  # positions a cache starts with; it doubles when full, up to its size


class KVCache:
    """Keys and values of every layer for one generation. Room grows with the answer (2048 positions, doubled when full, at most
    `size`: the prompt and the new tokens), so a short answer takes little memory and a long one is not copied often."""

    def __init__(self, layers: int, size: int = 0):
        self.size = size
        self.k: list[torch.Tensor | None] = [None] * layers
        self.v: list[torch.Tensor | None] = [None] * layers
        self.length = 0

    def get_seq_length(self) -> int:
        return self.length

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.length
        end = start + k.shape[2]
        have = self.k[layer]
        if have is None or end > have.shape[2]:
            room = max(GROW, 2 * have.shape[2]) if have is not None else GROW
            room = max(end, min(room, self.size) if self.size else room)
            shape = (k.shape[0], k.shape[1], room, k.shape[3])
            grown_k, grown_v = k.new_empty(shape), v.new_empty(shape)
            if have is not None:
                grown_k[:, :, :start] = have[:, :, :start]
                grown_v[:, :, :start] = self.v[layer][:, :, :start]
            self.k[layer], self.v[layer] = grown_k, grown_v
        self.k[layer][:, :, start:end] = k
        self.v[layer][:, :, start:end] = v
        return self.k[layer][:, :, :end], self.v[layer][:, :, :end]


class Attention(nn.Module):
    """Llama's attention (`mha_eager` of the release): q, k, v and o without bias, rotary positions, causal."""

    def __init__(self, cfg: DecoderConfig, layer: int):
        super().__init__()
        self.cfg, self.layer = cfg, layer
        self.q_proj = nn.Linear(cfg.hidden, cfg.heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden, cfg.kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden, cfg.kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.heads * cfg.head_dim, cfg.hidden, bias=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor, cache: KVCache | None) -> torch.Tensor:
        b, n, _ = x.shape
        d = self.cfg.head_dim
        q = self.q_proj(x).view(b, n, -1, d).transpose(1, 2)
        k = self.k_proj(x).view(b, n, -1, d).transpose(1, 2)
        v = self.v_proj(x).view(b, n, -1, d).transpose(1, 2)
        cos, sin = rotary(positions, d, self.cfg.rope_theta, v.dtype)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        past = 0 if cache is None else cache.length
        if cache is not None:
            k, v = cache.update(self.layer, k, v)
        if self.cfg.kv_heads != self.cfg.heads:
            k = k.repeat_interleave(self.cfg.heads // self.cfg.kv_heads, dim=1)
            v = v.repeat_interleave(self.cfg.heads // self.cfg.kv_heads, dim=1)
        if n == 1:
            out = F.scaled_dot_product_attention(q, k, v)
        elif past == 0:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:  # new tokens after cached ones: each sees the cache and the new ones up to itself
            allowed = torch.ones(n, past + n, dtype=torch.bool, device=x.device).tril(diagonal=past)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        return self.o_proj(out.transpose(1, 2).reshape(b, n, -1))


class MLP(nn.Module):
    def __init__(self, hidden: int, inner: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inner, bias=False)
        self.up_proj = nn.Linear(hidden, inner, bias=False)
        self.down_proj = nn.Linear(inner, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Gate(nn.Module):
    """`MoEGate`, greedy top-k: softmax scores of the routed experts (float32 inputs, as the release asks; under autocast the product
    is bf16 there too)."""

    def __init__(self, cfg: DecoderConfig):
        super().__init__()
        self.cfg = cfg
        self.weight = nn.Parameter(torch.empty(cfg.experts, cfg.hidden))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = F.linear(x.float(), self.weight.float())
        scores = logits.softmax(dim=-1, dtype=torch.float32)
        weight, idx = torch.topk(scores, k=self.cfg.top_k, dim=-1, sorted=False)
        if self.cfg.top_k > 1 and self.cfg.norm_topk:
            weight = weight / (weight.sum(dim=-1, keepdim=True) + 1e-20)
        return idx, weight * self.cfg.scaling


class Experts(nn.Module):
    """The routed experts of a layer, stacked: `gate_proj` and `up_proj` `[E, inner, hidden]`, `down_proj` `[E, hidden, inner]`."""

    def __init__(self, cfg: DecoderConfig):
        super().__init__()
        self.gate_proj = nn.Parameter(torch.empty(cfg.experts, cfg.moe, cfg.hidden))
        self.up_proj = nn.Parameter(torch.empty(cfg.experts, cfg.moe, cfg.hidden))
        self.down_proj = nn.Parameter(torch.empty(cfg.experts, cfg.hidden, cfg.moe))


class MoE(nn.Module):
    def __init__(self, cfg: DecoderConfig):
        super().__init__()
        self.gate = Gate(cfg)
        self.experts = Experts(cfg)
        self.shared_experts = MLP(cfg.hidden, cfg.moe * cfg.shared) if cfg.shared else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        idx, weight = self.gate(flat)
        ex = self.experts
        if flat.shape[0] == 1:  # one token: its experts' weights gathered (no host sync per token)
            sel = idx[0]
            h = flat[0]
            act = F.silu(torch.matmul(ex.gate_proj[sel], h)) * torch.matmul(ex.up_proj[sel], h)
            outs = torch.matmul(ex.down_proj[sel], act.unsqueeze(-1)).squeeze(-1)  # [k, hidden]
            y = (outs.type(weight.dtype) * weight[0].unsqueeze(-1)).sum(dim=0, keepdim=True).type(outs.dtype)
        else:  # `moe_infer`: the tokens sorted by expert, each expert on its own tokens
            counts = torch.zeros(flat.shape[0], ex.gate_proj.shape[0], dtype=idx.dtype, device=idx.device).scatter_(1, idx, 1).sum(dim=0)
            order = idx.view(-1).argsort()
            tokens = flat[order // idx.shape[1]]
            outs, start = [], 0
            for e, n in enumerate(counts.cpu().tolist()):
                if n == 0:
                    continue
                part = tokens[start:start + n]
                outs.append(F.linear(F.silu(F.linear(part, ex.gate_proj[e])) * F.linear(part, ex.up_proj[e]), ex.down_proj[e]))
                start += n
            out = torch.cat(outs, dim=0)
            placed = torch.empty_like(out)
            placed[order] = out
            y = placed.view(*idx.shape, -1).type(weight.dtype).mul_(weight.unsqueeze(-1)).sum(dim=1).type(placed.dtype)
        y = y.view(*shape)
        return y + self.shared_experts(x) if self.shared_experts is not None else y


class Layer(nn.Module):
    def __init__(self, cfg: DecoderConfig, layer: int):
        super().__init__()
        self.self_attn = Attention(cfg, layer)
        self.mlp = MoE(cfg) if cfg.is_moe(layer) else MLP(cfg.hidden, cfg.dense)
        self.input_layernorm = RMSNorm(cfg.hidden, cfg.eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden, cfg.eps)

    def forward(self, x: torch.Tensor, positions: torch.Tensor, cache: KVCache | None) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), positions, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class Model(nn.Module):
    """`model.*` of the release: the DeepEncoder's parts and the decoder."""

    def __init__(self, enc: E.EncoderConfig, dec: DecoderConfig):
        super().__init__()
        self.sam_model = E.SAMEncoder(enc)
        self.vision_model = E.CLIPEncoder(enc)
        self.projector = E.Projector(enc)
        self.image_newline = nn.Parameter(torch.zeros(enc.embed))
        self.view_seperator = nn.Parameter(torch.zeros(enc.embed))  # the release's spelling
        self.embed_tokens = nn.Embedding(dec.vocab, dec.hidden)
        self.layers = nn.ModuleList(Layer(dec, i) for i in range(dec.layers))
        self.norm = RMSNorm(dec.hidden, dec.eps)

    def forward(self, embeds: torch.Tensor, positions: torch.Tensor, cache: KVCache | None) -> torch.Tensor:
        x = embeds
        for layer in self.layers:
            x = layer(x, positions, cache)
        return self.norm(x)


class _Tokens:
    """The release's tokenizer (`tokenizer.json`, read by the tokenizers library) as the text runtime uses one."""

    def __init__(self, tok: Any):
        self.tok = tok

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": self.encode(text)}

    def encode(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def token_id(self, token: str) -> int | None:
        return self.tok.token_to_id(token)


class UnlimitedSVG(LLM):
    """The whole network as a text-runtime LLM (`generate_ids` drives it). `dtype` is the compute dtype: bf16 under autocast on a GPU,
    float32 on the processor."""

    def __init__(self, enc: E.EncoderConfig, dec: DecoderConfig, *, tokenizer: Any = None, bos: int = 0, eos: int = 1,
                 image_token: int | None = None, dtype: torch.dtype = torch.float32):
        model = Model(enc, dec)
        super().__init__(model, nn.Linear(dec.hidden, dec.vocab, bias=False), tokenizer=tokenizer, eos=(eos,))
        self.enc, self.dec = enc, dec
        self.bos, self.image_token = bos, image_token
        self.dtype = dtype
        self.static = False
        object.__setattr__(self, "_picture", None)  # the picture's embeddings for the first step (`reading`)

    def autocast(self) -> contextlib.AbstractContextManager:
        device = module_device(self.model)
        if torch.device(device).type == "cuda" and self.dtype in (torch.bfloat16, torch.float16):
            return torch.autocast("cuda", dtype=self.dtype)
        return contextlib.nullcontext()

    @torch.inference_mode()
    def read(self, pixels: torch.Tensor) -> torch.Tensor:
        """`[1, 3, S, S]` normalised pixels -> the `[tokens, hidden]` embeddings of the picture tokens."""
        m = self.model
        device = module_device(m)
        with self.autocast():
            return E.features(m.sam_model, m.vision_model, m.projector, m.image_newline, m.view_seperator,
                              pixels.to(device=device, dtype=self.dtype))

    @contextlib.contextmanager
    def reading(self, embeds: torch.Tensor, positions: list[int]) -> Iterator["UnlimitedSVG"]:
        """Generate with the picture: `embeds` replace the prompt tokens at `positions` on the first step."""
        object.__setattr__(self, "_picture", (embeds, torch.tensor(positions, dtype=torch.long)))
        try:
            yield self
        finally:
            object.__setattr__(self, "_picture", None)

    def new_cache(self) -> KVCache:
        return KVCache(self.dec.layers, self.cache_len)

    def set_fast(self, on: bool) -> "UnlimitedSVG":
        return self

    def step(self, ids: torch.Tensor, cache: KVCache | None) -> torch.Tensor:
        device = module_device(self.model)
        past = 0 if cache is None else cache.length
        ids = ids.to(device)
        with self.autocast():
            embeds = self.model.embed_tokens(ids)
            if past == 0 and self._picture is not None:
                feats, positions = self._picture
                embeds = embeds.clone()
                embeds[0, positions.to(device)] = feats.to(device=device, dtype=embeds.dtype)
            positions = torch.arange(past, past + ids.shape[1], device=device)
            hidden = self.model(embeds, positions, cache)
            logits = self.lm_head(hidden[:, -1:])[:, -1].float()
        if cache is not None:
            cache.length += ids.shape[1]
        return logits
