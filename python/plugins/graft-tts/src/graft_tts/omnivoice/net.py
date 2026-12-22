"""The OmniVoice network on plain torch: a Qwen3 stack that reads every position in both directions, a sum of eight codebook embeddings in
place of text embeddings where audio is, and one linear head for all eight codebooks. Follows k2-fsa/OmniVoice (Apache-2.0) models/omnivoice.py
and transformers' Qwen3 (Apache-2.0). Parameter names match the checkpoint (llm.*, audio_embeddings, audio_heads)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .config import LLMConfig, ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class Attention(nn.Module):
    def __init__(self, c: LLMConfig):
        super().__init__()
        self.c = c
        self.q_proj = nn.Linear(c.hidden, c.heads * c.head_dim, bias=False)
        self.k_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.heads * c.head_dim, c.hidden, bias=False)
        self.q_norm = RMSNorm(c.head_dim, c.eps)
        self.k_norm = RMSNorm(c.head_dim, c.eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        c = self.c
        b, n, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, n, c.heads, c.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, n, c.kv_heads, c.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(b, n, c.kv_heads, c.head_dim).transpose(1, 2)
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        if c.kv_heads != c.heads:
            k, v = k.repeat_interleave(c.heads // c.kv_heads, dim=1), v.repeat_interleave(c.heads // c.kv_heads, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(out.transpose(1, 2).reshape(b, n, c.heads * c.head_dim))


class MLP(nn.Module):
    def __init__(self, c: LLMConfig):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden, c.intermediate, bias=False)
        self.up_proj = nn.Linear(c.hidden, c.intermediate, bias=False)
        self.down_proj = nn.Linear(c.intermediate, c.hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, c: LLMConfig):
        super().__init__()
        self.self_attn = Attention(c)
        self.mlp = MLP(c)
        self.input_layernorm = RMSNorm(c.hidden, c.eps)
        self.post_attention_layernorm = RMSNorm(c.hidden, c.eps)

    def forward(self, x, cos, sin, mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class Stack(nn.Module):
    """Qwen3Model: token embeddings, the layers, the final norm; the mask is given (True where a position may be read)."""

    def __init__(self, c: LLMConfig):
        super().__init__()
        self.c = c
        self.embed_tokens = nn.Embedding(c.vocab, c.hidden)
        self.layers = nn.ModuleList([Layer(c) for _ in range(c.layers)])
        self.norm = RMSNorm(c.hidden, c.eps)

    def rope(self, n: int, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
        inv = 1.0 / (self.c.rope_theta ** (torch.arange(0, self.c.head_dim, 2, device=device, dtype=torch.float32) / self.c.head_dim))
        freqs = torch.arange(n, device=device, dtype=torch.float32)[:, None] * inv[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype)[None, None], emb.sin().to(dtype)[None, None]

    def forward(self, embeds: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        cos, sin = self.rope(embeds.shape[1], embeds.device, embeds.dtype)
        x = embeds
        for layer in self.layers:
            x = layer(x, cos, sin, mask)
        return self.norm(x)


class OmniVoice(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.llm = Stack(cfg.llm)
        self.audio_embeddings = nn.Embedding(cfg.codebooks * cfg.audio_vocab, cfg.llm.hidden)
        self.audio_heads = nn.Linear(cfg.llm.hidden, cfg.codebooks * cfg.audio_vocab, bias=False)

    def hidden(self, input_ids: torch.Tensor, audio_mask: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """input_ids [B, codebooks, L] (text ids repeated over the codebooks, or audio codes), audio_mask [B, L] bool, attention_mask
        [B, 1, L, L] bool -> hidden states [B, L, hidden]."""
        text = self.llm.embed_tokens(input_ids[:, 0, :])
        offsets = torch.arange(self.cfg.codebooks, device=input_ids.device) * self.cfg.audio_vocab
        shifted = input_ids * audio_mask.unsqueeze(1) + offsets.view(1, -1, 1)
        audio = self.audio_embeddings(shifted).sum(dim=1)
        return self.llm(torch.where(audio_mask.unsqueeze(-1), audio, text), attention_mask)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Hidden states [B, L, hidden] -> logits [B, codebooks, L, audio_vocab]."""
        b, n, _ = hidden.shape
        return self.audio_heads(hidden).view(b, n, self.cfg.codebooks, self.cfg.audio_vocab).permute(0, 2, 1, 3)
