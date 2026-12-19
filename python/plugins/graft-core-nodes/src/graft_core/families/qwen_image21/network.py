"""The Qwen-Image 2.1 transformer (ported from diffusers `transformer_qwenimage21.py`, Apache-2.0; SOURCE.md).

Single stream: text tokens and image latents share one sequence. Condition-image tokens take the vision slots the text
encoder reserved (one slot = a 2x2 group of latent tokens; the latent tokens fill a picture's slots in row-major order,
as the reference does), the target image's tokens are appended. One shared
`modulation` projection feeds every block. Attention is block-causal: text is causal, every image block is
bidirectional and sees everything before it. With `causal_condition` the text and condition-image tokens are
modulated from t = 0, so their keys and values do not depend on the step: `KVCache` keeps them after the first call
and later calls compute only the target tokens.

Module names are the single-file (ComfyUI-style) ones, with the SwiGLU gate and up projections fused in
`img_mlp.gate_up` (gate rows first); diffusers-layout files are fused at load (`loaders.py`). Attention goes through
`graft_core.components.attention` (exact multi-pass prefill, as diffusers' `QwenImage21AttnProcessor`), the block loop
through `graft_core.patches.run_blocks`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from diffusers.models.normalization import RMSNorm
from diffusers.models.transformers.transformer_qwenimage21 import (
    QwenImage21AdaLayerNormContinuous,
    QwenImage21Rope,
    QwenImage21TextProjection,
    QwenImage21TimestepProjEmbeddings,
    QwenImage21Transformer2DModel,
    _qwenimage21_prefix_segments,
    _select_modulation_rows,
    apply_rotary_emb_qwen,
)
from torch import nn

from graft_core import patches
from graft_core.components.attention import attention
from graft_core.families.qwen_image21 import config as C

SLOT_TOKENS = 4  # latent tokens per vision slot of the text encoder
PATCH_NAME = "qwen_image21"
_PLAIN = {"BF16", "F16", "F32", "I8", "F8_E4M3", "F8_E5M2"}


@dataclass(frozen=True)
class NetConfig:
    layers: int = 32
    inner: int = 4096
    head_dim: int = C.HEAD_DIM
    in_channels: int = C.LATENT_CHANNELS
    out_channels: int = C.LATENT_CHANNELS
    context_in: int = 4096
    mlp_hidden: int = 4096 * C.MLP_RATIO

    @property
    def heads(self) -> int:
        return self.inner // self.head_dim


def config_from(header: dict[str, Any]) -> NetConfig:
    """Sizes from a header (network names, prefix stripped; values have `.shape`, optionally `.dtype`)."""

    def shape(key: str) -> tuple[int, ...]:
        return tuple(int(d) for d in getattr(header[key], "shape", header[key]))

    inner, cin = shape("img_in.weight")
    blocks = {int(k.split(".")[1]) for k in header if k.startswith("transformer_blocks.")}
    if not blocks:
        raise ValueError("no transformer_blocks.* tensors")
    out_w = header.get("transformer_blocks.0.img_mlp.out.weight")
    dtype = str(getattr(out_w, "dtype", "BF16"))
    plain = dtype in _PLAIN or dtype.startswith(("Q", "IQ", "TQ"))  # GGUF headers give logical shapes
    mlp = shape("transformer_blocks.0.img_mlp.out.weight")[1] if out_w is not None and plain else inner * C.MLP_RATIO
    return NetConfig(layers=max(blocks) + 1, inner=inner, head_dim=shape("transformer_blocks.0.attn.norm_q.weight")[0],
                     in_channels=cin, out_channels=shape("proj_out.weight")[0], context_in=shape("txt_in.in_layer.weight")[1],
                     mlp_hidden=mlp)


class KVCache:
    """Prefix (text and condition-image) keys and values per block after RoPE, `[B, P, H, D]`."""

    def __init__(self, layers: int):
        self.k: list[torch.Tensor | None] = [None] * layers
        self.v: list[torch.Tensor | None] = [None] * layers
        self.prefix = 0

    @property
    def filled(self) -> bool:
        return self.k[-1] is not None


@dataclass
class Pass:
    """One forward's attention plan: prefill (`segments` set) or cached decode, the cache and the key mask."""

    segments: list[tuple[int, int, bool]] | None
    key_valid: torch.Tensor | None  # [B, S_k] bool
    cache: KVCache | None
    mode: str | None  # None | "extract" | "cached"
    prefix: int


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int, eps: float):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        inner = heads * head_dim
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_k = nn.Linear(dim, inner, bias=False)
        self.to_v = nn.Linear(dim, inner, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(inner, dim, bias=False), nn.Dropout(0.0)])
        self.norm_q = RMSNorm(head_dim, eps=eps)
        self.norm_k = RMSNorm(head_dim, eps=eps)

    def forward(self, x: torch.Tensor, rope: torch.Tensor, plan: Pass, index: int) -> torch.Tensor:
        q = self.to_q(x).unflatten(-1, (-1, self.head_dim))
        k = self.to_k(x).unflatten(-1, (-1, self.head_dim))
        v = self.to_v(x).unflatten(-1, (-1, self.head_dim))
        q = self.norm_q(q).to(v.dtype)
        k = self.norm_k(k).to(v.dtype)
        q = apply_rotary_emb_qwen(q, rope, use_real=False)
        k = apply_rotary_emb_qwen(k, rope, use_real=False)
        if plan.mode == "extract":
            plan.cache.k[index] = k[:, : plan.prefix].clone()
            plan.cache.v[index] = v[:, : plan.prefix].clone()
        elif plan.mode == "cached":
            k = torch.cat([plan.cache.k[index], k], dim=1)
            v = torch.cat([plan.cache.v[index], v], dim=1)
        if plan.segments is None:  # decode: the target's queries over [cached prefix, target]
            mask = None if plan.key_valid is None else plan.key_valid[:, None, None, :]
            out = attention(q, k, v, mask=mask, layout="bshd", own=True)
        else:
            out = _prefill(q, k, v, plan)
        out = out.flatten(2, 3).type_as(q)
        return self.to_out[1](self.to_out[0](out))


def _prefill(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, plan: Pass) -> torch.Tensor:
    """Block-causal attention, one call per prefix segment plus one for the target block: every segment sees the keys
    before it and its own block, a text segment causally; padded text keys are dropped."""
    outs = []
    valid = plan.key_valid
    for start, end, is_text in plan.segments:
        mask = None
        if is_text:
            n = end - start
            mask = torch.cat([torch.ones(n, start, dtype=torch.bool, device=q.device),
                              torch.tril(torch.ones(n, n, dtype=torch.bool, device=q.device))], dim=1)[None, None]
        if valid is not None:
            kv = valid[:, None, None, :end]
            mask = kv if mask is None else (mask & kv)
        outs.append(attention(q[:, start:end], k[:, :end], v[:, :end], mask=mask, layout="bshd", own=False))
    outs.append(attention(q[:, plan.prefix:], k, v, mask=None if valid is None else valid[:, None, None, :], layout="bshd", own=True))
    return torch.cat(outs, dim=1)


class FeedForward(nn.Module):
    """SwiGLU with the gate and up projections in one GEMM (gate rows first)."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.out = nn.Linear(hidden, dim, bias=False)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.out(self.act(gate) * up)


class Block(nn.Module):
    def __init__(self, cfg: NetConfig, eps: float = C.EPS):
        super().__init__()
        self.img_norm1 = nn.LayerNorm(cfg.inner, elementwise_affine=False, eps=eps)
        self.attn = Attention(cfg.inner, cfg.heads, cfg.head_dim, eps)
        self.img_norm2 = nn.LayerNorm(cfg.inner, elementwise_affine=False, eps=eps)
        self.img_mlp = FeedForward(cfg.inner, cfg.mlp_hidden)

    @staticmethod
    def _modulate(x: torch.Tensor, mod: torch.Tensor, rows: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        scale, gate = mod.chunk(2, dim=-1)
        return x * (1 + _select_modulation_rows(scale, rows)), _select_modulation_rows(gate, rows)

    def forward(self, x: torch.Tensor, modulation: torch.Tensor, rope: torch.Tensor, rows: torch.Tensor | None, plan: Pass,
                index: int) -> torch.Tensor:
        mod1, mod2 = modulation.chunk(2, dim=-1)
        h, gate1 = self._modulate(self.img_norm1(x), mod1, rows)
        x = x + gate1.tanh() * self.attn(h, rope, plan, index)
        h, gate2 = self._modulate(self.img_norm2(x), mod2, rows)
        x = x + gate2.tanh() * self.img_mlp(h)
        if x.dtype == torch.float16:
            x = x.clip(-65504, 65504)
        return x


class QwenImage21Transformer(nn.Module):
    def __init__(self, cfg: NetConfig = NetConfig(), *, causal_condition: bool = True):
        super().__init__()
        self.cfg, self.causal_condition = cfg, causal_condition
        inner = cfg.inner
        self.pos_embed = QwenImage21Rope(theta=C.ROPE_THETA, axes_dim=list(C.ROPE_AXES))
        self.time_text_embed = QwenImage21TimestepProjEmbeddings(embedding_dim=inner)
        self.txt_in = QwenImage21TextProjection(cfg.context_in, inner, eps=C.EPS)
        self.img_in = nn.Linear(cfg.in_channels, inner, bias=False)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(inner, 4 * inner, bias=False))
        self.transformer_blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])
        self.norm_out = QwenImage21AdaLayerNormContinuous(inner, inner, eps=C.EPS)
        self.proj_out = nn.Linear(inner, cfg.out_channels, bias=False)

    def forward(self, hidden: torch.Tensor, context: torch.Tensor, timestep: torch.Tensor, img_shapes: list[tuple[int, int, int]],
                slot_mask: torch.Tensor | None = None, *, context_mask: torch.Tensor | None = None, cache: KVCache | None = None,
                patch_ctx: patches.PatchContext | None = None) -> torch.Tensor:
        """`hidden` [B, N, C] packed latents (condition images first, the target last, row-major tokens), `context`
        [B, L, D] text-encoder states whose `slot_mask` [L] positions are condition-image slots, `timestep` [B] in [0, 1],
        `img_shapes` the (frames, h, w) token grid of each image block. Returns the target's prediction [B, N_target, C]."""
        b, length = context.shape[0], context.shape[1]
        dev = hidden.device
        if slot_mask is None:
            slot_mask = torch.zeros(length, dtype=torch.bool, device=dev)
        slot_mask = slot_mask.to(dev).bool().reshape(-1)
        n_target = math.prod(img_shapes[-1])
        h = self.img_in(hidden)
        txt = self.txt_in(context)
        repeats = torch.where(slot_mask, SLOT_TOKENS, 1)
        image_pad = torch.cat([torch.repeat_interleave(slot_mask, repeats), torch.ones(n_target, dtype=torch.bool, device=dev)])
        joint = torch.cat([txt.repeat_interleave(repeats, dim=1), txt.new_zeros(b, n_target, txt.shape[2])], dim=1)
        joint[:, image_pad] = h.to(joint.dtype)
        rope = self.pos_embed(list(img_shapes), image_pad, device=dev)
        image_ids, target = QwenImage21Transformer2DModel.build_token_metadata(image_pad, list(img_shapes))

        t = timestep.to(h.dtype).reshape(-1)
        if self.causal_condition:
            t = torch.cat([t, t.new_zeros(1)])
            rows = target
        else:
            rows = None
        temb = self.time_text_embed(t, h)
        modulation = self.modulation(temb)

        key_valid = None
        if context_mask is not None:
            key_valid = torch.ones(b, image_pad.shape[0], dtype=torch.bool, device=dev)
            text_pos = (~image_pad).nonzero(as_tuple=True)[0]
            key_valid[:, text_pos] = context_mask.to(dev).bool()[:, ~slot_mask]
        prefix = int((~target).sum())
        if cache is not None and not self.causal_condition:
            raise ValueError("the KV cache needs causal_condition (text tokens modulated from t = 0)")
        if cache is not None and cache.filled:
            if cache.prefix != prefix:
                raise ValueError(f"the KV cache holds a prefix of {cache.prefix} tokens, this call has {prefix}")
            joint, rope = joint[:, prefix:], rope[prefix:]
            rows = None if rows is None else rows[prefix:]
            plan = Pass(None, key_valid, cache, "cached", prefix)
        else:
            if cache is not None:
                cache.prefix = prefix
            plan = Pass(_qwenimage21_prefix_segments(image_ids, prefix), key_valid, cache, None if cache is None else "extract", prefix)

        def call(block: nn.Module, x: torch.Tensor, i: int) -> torch.Tensor:
            return block(x, modulation, rope, rows, plan, i)

        # Patch context (model patches such as a Fun ControlNet): the token layout of this call (the joint sequence is
        # [prefix, target] on a prefill and the target alone on a cached step; the target is always the last
        # `target_tokens`), and what a patch needs to run extra blocks of this network's kind on it.
        pctx = patch_ctx or patches.PatchContext()
        pctx.extras.update(prefix=prefix, target_tokens=n_target, cached=plan.mode == "cached", img_shapes=list(img_shapes),
                           temb=temb, modulation=modulation, rope=rope, rows=rows, plan=plan, block_call=call)
        joint = patches.point(f"{PATCH_NAME}.pre_blocks", joint, pctx)
        joint = patches.run_blocks(PATCH_NAME, joint, pctx, self.transformer_blocks, call)
        out = joint[:, -n_target:]
        tail = None if rows is None else torch.ones(n_target, dtype=torch.bool, device=dev)
        out = self.norm_out(out, temb, tail)
        return self.proj_out(out)
