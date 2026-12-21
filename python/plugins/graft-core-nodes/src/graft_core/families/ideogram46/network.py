"""The Ideogram 4.6 dev transformer (ported from diffusers' `transformer_ideogram4_6.py`, Apache-2.0; SOURCE.md).

One stream over the packed sequence [text][references][image]: the text tokens are 13 Qwen3-VL hidden states per token
(RMS-normed, projected), the references VAE latents packed 4x4 (projected), the image the 2x2-packed noisy latent
(projected); a learnt embedding marks the image tokens and another the reference tokens. Every block is adaLN on the
time alone (scale and a tanh gate per branch, sandwich RMS norms) with full attention over the sequence and an
interleaved multi-axis RoPE: text positions (n, n, n), references continue after the text as Qwen-VL lays out pictures,
image positions (0, row, column) + 65536. Only the image tokens are read out.

Module names are those of the single-file (ComfyUI) release, with the attention's q, k and v in one `attention.qkv`
and its output `attention.o`; the rest are diffusers' (Ideogram's) own. Attention goes through
`graft_core.components.attention`, the block loop through `graft_core.patches.run_blocks`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from diffusers.models.normalization import RMSNorm
from diffusers.models.transformers.transformer_ideogram4 import Ideogram4EmbedScalar, Ideogram4FinalLayer, _rotate_half
from torch import nn

from graft_core import patches
from graft_core.components.attention import attention
from graft_core.families.ideogram46 import config as C

PATCH_NAME = "ideogram46"


@dataclass(frozen=True)
class NetConfig:
    layers: int = 34
    inner: int = 4608
    head_dim: int = C.HEAD_DIM
    in_channels: int = C.LATENT_CHANNELS
    ref_channels: int = C.LATENT_CHANNELS * C.REFERENCE_PATCH
    mlp_hidden: int = 12288
    adaln_dim: int = 512
    text_dim: int = 53248

    @property
    def heads(self) -> int:
        return self.inner // self.head_dim


def config_from(header: dict[str, Any]) -> NetConfig:
    """Sizes from a header (network names, prefix stripped; values have `.shape`)."""

    def shape(key: str) -> tuple[int, ...]:
        return tuple(int(d) for d in getattr(header[key], "shape", header[key]))

    blocks = {int(k.split(".")[1]) for k in header if k.startswith("layers.")}
    if not blocks:
        raise ValueError("no layers.* tensors")
    inner, cin = shape("input_proj.weight")
    return NetConfig(layers=max(blocks) + 1, inner=inner, head_dim=shape("layers.0.attention.norm_q.weight")[0], in_channels=cin,
                     ref_channels=shape("ref_latent_proj.weight")[1], mlp_hidden=shape("layers.0.feed_forward.w1.weight")[0],
                     adaln_dim=shape("adaln_proj.weight")[0], text_dim=shape("llm_cond_norm.weight")[0])


def rope(positions: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """cos, sin `[L, head_dim]` (float32) of `positions` `[L, 3]` (t, h, w): diffusers' `Ideogram46MRoPE`, the h and w
    frequencies interleaved into the t ones (indexes 1 and 2 mod 3 of the first 3 x section entries)."""
    inv = 1.0 / (C.ROPE_THETA ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device) / head_dim))
    freqs = positions.float().T[:, :, None] * inv[None, None, :]  # [3, L, head_dim / 2]
    out = freqs[0].clone()
    for axis, offset in ((1, 1), (2, 2)):
        idx = torch.arange(offset, C.MROPE_SECTION[axis] * 3, 3, device=positions.device)
        out[:, idx] = freqs[axis][:, idx]
    emb = torch.cat((out, out), dim=-1)
    return emb.cos(), emb.sin()


def reference_positions(grids: list[tuple[int, int]], start: int) -> torch.Tensor:
    """(t, h, w) of the reference tokens after `start` text tokens: Qwen-VL's layout of `[vision_start, picture] * n`
    (each grid one past the previous block, which advances by its longer side), moved so the first lands on `start`."""
    blocks, nxt = [], 0
    for gh, gw in grids:
        offset = nxt + 1
        h = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1)
        w = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
        blocks.append(torch.stack([torch.zeros_like(h), h, w], dim=1) + offset)
        nxt = offset + max(gh, gw)
    pos = torch.cat(blocks)
    return pos - int(pos.min()) + start


def positions(text: int, grids: list[tuple[int, int]], grid: tuple[int, int]) -> torch.Tensor:
    """`[text + references + image, 3]` positions of the packed sequence."""
    t = torch.arange(text)
    parts = [torch.stack([t, t, t], dim=1)]
    if grids:
        parts.append(reference_positions(grids, text))
    gh, gw = grid
    h = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1)
    w = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
    parts.append(torch.stack([torch.zeros_like(h), h, w], dim=1) + C.IMAGE_POSITION_OFFSET)
    return torch.cat(parts)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        self.qkv = nn.Linear(dim, 3 * heads * head_dim, bias=False)
        self.o = nn.Linear(heads * head_dim, dim, bias=False)
        self.norm_q = RMSNorm(head_dim, eps=1e-5, elementwise_affine=True)
        self.norm_k = RMSNorm(head_dim, eps=1e-5, elementwise_affine=True)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        q, k, v = (t.unflatten(-1, (self.heads, self.head_dim)) for t in self.qkv(x).chunk(3, dim=-1))
        q, k = self.norm_q(q), self.norm_k(k)
        cos, sin = cos[None, :, None], sin[None, :, None]
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        out = attention(q.to(v.dtype), k.to(v.dtype), v, layout="bshd")
        return self.o(out.flatten(2, 3))


class FeedForward(nn.Module):
    """SwiGLU: w2(silu(w1 x) * w3 x)."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        dim = cfg.inner
        self.attention = Attention(dim, cfg.heads, cfg.head_dim)
        self.feed_forward = FeedForward(dim, cfg.mlp_hidden)
        self.attention_norm1 = RMSNorm(dim, eps=C.EPS, elementwise_affine=True)
        self.ffn_norm1 = RMSNorm(dim, eps=C.EPS, elementwise_affine=True)
        self.attention_norm2 = RMSNorm(dim, eps=C.EPS, elementwise_affine=True)
        self.ffn_norm2 = RMSNorm(dim, eps=C.EPS, elementwise_affine=True)
        self.adaln_modulation = nn.Linear(cfg.adaln_dim, 4 * dim, bias=True)

    def forward(self, x: torch.Tensor, adaln: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaln_modulation(adaln).chunk(4, dim=-1)
        x = x + torch.tanh(gate_msa) * self.attention_norm2(self.attention(self.attention_norm1(x) * (1.0 + scale_msa), cos, sin))
        x = x + torch.tanh(gate_mlp) * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * (1.0 + scale_mlp)))
        return x


class Ideogram46Transformer(nn.Module):
    def __init__(self, cfg: NetConfig = NetConfig()):
        super().__init__()
        self.cfg = cfg
        dim = cfg.inner
        self.input_proj = nn.Linear(cfg.in_channels, dim, bias=True)
        self.ref_latent_proj = nn.Linear(cfg.ref_channels, dim, bias=True)
        self.llm_cond_norm = RMSNorm(cfg.text_dim, eps=1e-6, elementwise_affine=True)
        self.llm_cond_proj = nn.Linear(cfg.text_dim, dim, bias=True)
        self.t_embedding = Ideogram4EmbedScalar(dim, input_range=(0.0, 1.0))
        self.adaln_proj = nn.Linear(dim, cfg.adaln_dim, bias=True)
        self.embed_image_indicator = nn.Embedding(2, dim)
        self.reference_latent_indicator = nn.Embedding(2, dim)
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])
        self.final_layer = Ideogram4FinalLayer(dim, cfg.in_channels, cfg.adaln_dim)

    def forward(self, hidden: torch.Tensor, context: torch.Tensor, timestep: torch.Tensor, grid: tuple[int, int],
                references: torch.Tensor | None = None, reference_grids: list[tuple[int, int]] | None = None, *,
                patch_ctx: patches.PatchContext | None = None) -> torch.Tensor:
        """`hidden` [B, N, C] the packed image tokens (row-major), `context` [B, L, 53248] the text features, `timestep`
        [B] the model time (0 = noise, 1 = clean), `grid` the image's token rows and columns, `references` [B, R, 4C] the
        reference tokens of `reference_grids` in order. Returns the velocity of the image tokens [B, N, C]."""
        b, n = hidden.shape[:2]
        length = context.shape[1]
        grids = list(reference_grids or [])
        dev = hidden.device
        flag = self.embed_image_indicator.weight
        ref_flag = self.reference_latent_indicator.weight
        text = self.llm_cond_proj(self.llm_cond_norm(context)) + flag[0] + ref_flag[0]
        image = self.input_proj(hidden) + flag[1] + ref_flag[0]
        parts = [text]
        if references is not None and references.shape[1]:
            parts.append(self.ref_latent_proj(references) + flag[0] + ref_flag[1])
        else:
            grids = []
        x = torch.cat([*parts, image], dim=1)
        cos, sin = (t.to(x.dtype) for t in rope(positions(length, grids, grid).to(dev), self.cfg.head_dim))
        adaln = F.silu(self.adaln_proj(self.t_embedding(timestep).unsqueeze(1)))

        def call(block: nn.Module, h: torch.Tensor, i: int) -> torch.Tensor:
            return block(h, adaln, cos, sin)

        pctx = patch_ctx or patches.PatchContext()
        pctx.extras.update(prefix=x.shape[1] - n, target_tokens=n, grid=grid, adaln=adaln, rope=(cos, sin), block_call=call)
        x = patches.point(f"{PATCH_NAME}.pre_blocks", x, pctx)
        x = patches.run_blocks(PATCH_NAME, x, pctx, self.layers, call)
        return self.final_layer(x[:, -n:], conditioning=adaln)
