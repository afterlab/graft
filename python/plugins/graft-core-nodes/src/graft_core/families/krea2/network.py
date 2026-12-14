"""The Krea 2 transformer, ported from diffusers `transformer_krea2.py` (Copyright 2026 Krea AI and The HuggingFace Team,
Apache-2.0; SOURCE.md) with the original krea-ai/krea-2 parameter names the released files and LoRAs use.

Single stream: the fused text tokens come first, the 2x2-packed image tokens after them, and every block attends over
the joint sequence (padded text keys masked). Text conditioning is a stack of K encoder hidden states per token
`[B, L, K, D]`: two `layerwise_blocks` attend across the K axis of every token, `projector` collapses it, two
`refiner_blocks` attend across the tokens, `txtmlp` projects to the transformer width. One time embedding feeds a
shared modulation (`tproj`) that every block offsets by its own learned table (`mod.lin`, six vectors flattened).
Attention is grouped-query with q/k RMSNorm, 3-axis RoPE (text at the origin, image tokens at (0, row, col)) and a
sigmoid output gate; every RMSNorm scales by 1 + weight and normalises in float32. Attention goes through
`graft_core.components.attention`, the block loop through `graft_core.patches.run_blocks`. Reference editing (`edit.py`)
joins clean reference tokens after the image tokens at their own positions (frame 1, 2) and reads only the target back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers.transformer_krea2 import Krea2RotaryPosEmbed
from torch import nn

from graft_core import patches
from graft_core.components.attention import attention
from graft_core.families.krea2 import config as C

PATCH_NAME = "krea2"


@dataclass(frozen=True)
class NetConfig:
    layers: int = 28
    inner: int = 6144
    head_dim: int = 128
    kv_heads: int = 12
    mlp_hidden: int = 16384
    in_channels: int = 64
    time_dim: int = 256
    text_dim: int = 2560
    text_layers: int = 12
    text_head_dim: int = 128
    text_kv_heads: int = 20
    text_mlp_hidden: int = 6912
    layerwise_blocks: int = 2
    refiner_blocks: int = 2

    @property
    def heads(self) -> int:
        return self.inner // self.head_dim

    @property
    def text_heads(self) -> int:
        return self.text_dim // self.text_head_dim


def config_from(header: dict[str, Any]) -> NetConfig:
    """Sizes from a header in the original names (prefix stripped; values have `.shape`)."""

    def shape(key: str) -> tuple[int, ...]:
        return tuple(int(d) for d in getattr(header[key], "shape", header[key]))

    def count(prefix: str) -> int:
        found = {int(k[len(prefix):].split(".")[0]) for k in header if k.startswith(prefix)}
        if not found:
            raise ValueError(f"no {prefix}* tensors")
        return max(found) + 1

    inner, cin = shape("first.weight")
    head_dim = shape("blocks.0.attn.qknorm.qnorm.scale")[0]
    text_dim = shape("txtmlp.0.scale")[0]
    text_head_dim = shape("txtfusion.refiner_blocks.0.attn.qknorm.qnorm.scale")[0]
    return NetConfig(layers=count("blocks."), inner=inner, head_dim=head_dim, kv_heads=shape("blocks.0.attn.wk.weight")[0] // head_dim,
                     mlp_hidden=shape("blocks.0.mlp.gate.weight")[0], in_channels=cin, time_dim=shape("tmlp.0.weight")[1],
                     text_dim=text_dim, text_layers=shape("txtfusion.projector.weight")[1], text_head_dim=text_head_dim,
                     text_kv_heads=shape("txtfusion.refiner_blocks.0.attn.wk.weight")[0] // text_head_dim,
                     text_mlp_hidden=shape("txtfusion.refiner_blocks.0.mlp.gate.weight")[0],
                     layerwise_blocks=count("txtfusion.layerwise_blocks."), refiner_blocks=count("txtfusion.refiner_blocks."))


class RMSNorm(nn.Module):
    """Zero-centred RMSNorm: the multiplier is 1 + scale, the normalisation runs in float32."""

    def __init__(self, dim: int, eps: float = C.EPS):
        super().__init__()
        self.dim, self.eps = dim, eps
        self.scale = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), (self.dim,), weight=self.scale.float() + 1.0, eps=self.eps).to(x.dtype)


class QKNorm(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        self.qnorm = RMSNorm(head_dim)
        self.knorm = RMSNorm(head_dim)


class Table(nn.Module):
    """A learned modulation table (`lin`): the block's six vectors flattened, the final layer's two as rows."""

    def __init__(self, *shape: int):
        super().__init__()
        self.lin = nn.Parameter(torch.zeros(*shape))


class Attention(nn.Module):
    """Grouped-query self-attention with q/k RMSNorm, optional RoPE and a sigmoid output gate."""

    def __init__(self, dim: int, heads: int, kv_heads: int, head_dim: int):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, head_dim
        inner = heads * head_dim
        self.wq = nn.Linear(dim, inner, bias=False)
        self.wk = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.wv = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.gate = nn.Linear(dim, inner, bias=False)
        self.qknorm = QKNorm(head_dim)
        self.wo = nn.Linear(inner, dim, bias=False)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None, mask: torch.Tensor | None) -> torch.Tensor:
        q = self.wq(x).unflatten(-1, (self.heads, self.head_dim))
        k = self.wk(x).unflatten(-1, (self.kv_heads, self.head_dim))
        v = self.wv(x).unflatten(-1, (self.kv_heads, self.head_dim))
        gate = self.gate(x)
        q = self.qknorm.qnorm(q)
        k = self.qknorm.knorm(k)
        if rope is not None:
            q = apply_rotary_emb(q, rope, sequence_dim=1)
            k = apply_rotary_emb(k, rope, sequence_dim=1)
        groups = self.heads // self.kv_heads
        if groups > 1:  # repeated heads: every SDPA kernel takes a mask with them (as the reference does)
            k = k.repeat_interleave(groups, dim=2)
            v = v.repeat_interleave(groups, dim=2)
        out = attention(q, k, v, mask=mask, layout="bshd").flatten(2, 3)
        return self.wo(out * torch.sigmoid(gate))


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class TextBlock(nn.Module):
    """Pre-norm block of the text fusion (no RoPE, no time modulation)."""

    def __init__(self, dim: int, heads: int, kv_heads: int, head_dim: int, hidden: int):
        super().__init__()
        self.prenorm = RMSNorm(dim)
        self.postnorm = RMSNorm(dim)
        self.attn = Attention(dim, heads, kv_heads, head_dim)
        self.mlp = SwiGLU(dim, hidden)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.prenorm(x), None, mask)
        return x + self.mlp(self.postnorm(x))


class TextFusion(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()

        def block() -> TextBlock:
            return TextBlock(cfg.text_dim, cfg.text_heads, cfg.text_kv_heads, cfg.text_head_dim, cfg.text_mlp_hidden)

        self.layerwise_blocks = nn.ModuleList([block() for _ in range(cfg.layerwise_blocks)])
        self.projector = nn.Linear(cfg.text_layers, 1, bias=False)
        self.refiner_blocks = nn.ModuleList([block() for _ in range(cfg.refiner_blocks)])

    def forward(self, states: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """`states` [B, L, K, D] -> [B, L, D]; `mask` [B, 1, 1, L] marks the valid text keys of the refiner blocks."""
        b, length, k, d = states.shape
        x = states.reshape(b * length, k, d)
        for blk in self.layerwise_blocks:
            x = blk(x.contiguous())
        x = self.projector(x.reshape(b, length, k, d).permute(0, 1, 3, 2)).squeeze(-1)
        for blk in self.refiner_blocks:
            x = blk(x, mask)
        return x


class Block(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.mod = Table(6 * cfg.inner)
        self.prenorm = RMSNorm(cfg.inner)
        self.postnorm = RMSNorm(cfg.inner)
        self.attn = Attention(cfg.inner, cfg.heads, cfg.kv_heads, cfg.head_dim)
        self.mlp = SwiGLU(cfg.inner, cfg.mlp_hidden)

    def forward(self, x: torch.Tensor, temb_mod: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], mask: torch.Tensor | None) -> torch.Tensor:
        mod = temb_mod.unflatten(-1, (6, -1)) + self.mod.lin.unflatten(-1, (6, -1))
        prescale, preshift, pregate, postscale, postshift, postgate = mod.unbind(-2)
        x = x + pregate * self.attn((1.0 + prescale) * self.prenorm(x) + preshift, rope, mask)
        return x + postgate * self.mlp((1.0 + postscale) * self.postnorm(x) + postshift)


class FinalLayer(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.modulation = Table(2, cfg.inner)
        self.norm = RMSNorm(cfg.inner)
        self.linear = nn.Linear(cfg.inner, cfg.in_channels, bias=True)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        scale, shift = (temb + self.modulation.lin).chunk(2, dim=1)
        return self.linear((1.0 + scale) * self.norm(x) + shift)


class Krea2Transformer(nn.Module):
    def __init__(self, cfg: NetConfig = NetConfig()):
        super().__init__()
        if cfg.head_dim != sum(C.ROPE_AXES):
            raise ValueError(f"head width {cfg.head_dim} does not match the RoPE axes {C.ROPE_AXES}")
        self.cfg = cfg
        inner = cfg.inner
        self.first = nn.Linear(cfg.in_channels, inner, bias=True)
        self.tmlp = nn.Sequential(nn.Linear(cfg.time_dim, inner), nn.GELU(approximate="tanh"), nn.Linear(inner, inner))
        self.tproj = nn.Sequential(nn.GELU(approximate="tanh"), nn.Linear(inner, 6 * inner))
        self.txtfusion = TextFusion(cfg)
        self.txtmlp = nn.Sequential(RMSNorm(cfg.text_dim), nn.Linear(cfg.text_dim, inner), nn.GELU(approximate="tanh"), nn.Linear(inner, inner))
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])
        self.last = FinalLayer(cfg)
        self.rope = Krea2RotaryPosEmbed(theta=C.ROPE_THETA, axes_dim=list(C.ROPE_AXES))
        self._rope_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def time_embedding(self, timestep: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Cos-first sinusoid of 1000 t, then the MLP: [B, 1, inner]."""
        half = self.cfg.time_dim // 2
        freqs = torch.exp(-math.log(1e4) * torch.arange(half, dtype=torch.float32, device=timestep.device) / half)
        args = (timestep.float() * 1e3)[:, None, None] * freqs
        return self.tmlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(dtype))

    def rotary(self, text_len: int, grid: tuple[int, int], device: torch.device,
               extra: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """RoPE of text (at the origin), the target grid at frame 0 and, after them, `extra` ids [R, 3] (references)."""
        key = (text_len, grid, str(device), None if extra is None else (tuple(extra.shape), hash(extra.numpy().tobytes())))
        cached = self._rope_cache.get(key)
        if cached is None:
            h, w = grid
            image = torch.zeros(h, w, 3, device=device)
            image[..., 1] = torch.arange(h, device=device)[:, None]
            image[..., 2] = torch.arange(w, device=device)[None, :]
            parts = [torch.zeros(text_len, 3, device=device), image.reshape(h * w, 3)]
            if extra is not None:
                parts.append(extra.to(device=device, dtype=torch.float32))
            cached = self.rope(torch.cat(parts))
            if len(self._rope_cache) > 8:
                self._rope_cache.clear()
            self._rope_cache[key] = cached
        return cached

    def forward(self, hidden: torch.Tensor, context: torch.Tensor, timestep: torch.Tensor, grid: tuple[int, int], *,
                context_mask: torch.Tensor | None = None, references: dict[str, Any] | None = None,
                patch_ctx: patches.PatchContext | None = None) -> torch.Tensor:
        """`hidden` [B, N, 64] packed latents (row-major over the `grid` (h, w) of 2x2 patches), `context` [B, L, K, D]
        stacked text-encoder states, `timestep` [B] flow time in [0, 1], `context_mask` [B, L] valid text tokens (None:
        all). `references` (reference editing, `edit.call_references`): clean packed tokens [B, R, 64] joined after the
        target at the same time, their ids [R, 3] and per-reference (token count, boost). Returns the velocity [B, N, 64]."""
        b, n = hidden.shape[0], hidden.shape[1]
        length = context.shape[1]
        temb = self.time_embedding(timestep, hidden.dtype)
        temb_mod = self.tproj(temb)
        text_mask = valid = None
        if context_mask is not None:
            valid = context_mask.to(hidden.device).bool()
            text_mask = valid[:, None, None, :]
        txt = self.txtmlp(self.txtfusion(context, text_mask))
        joint = torch.cat([txt, self.first(hidden)], dim=1)
        r = 0
        if references is None:
            rope = self.rotary(length, grid, hidden.device)
        else:
            refs = references["tokens"].to(hidden.device, hidden.dtype)
            r = refs.shape[1]
            joint = torch.cat([joint, self.first(refs)], dim=1)
            rope = self.rotary(length, grid, hidden.device, references["ids"])
        mask = self.joint_mask(valid, b, length, n, r, None if references is None else references["spans"], hidden.dtype, hidden.device)

        pctx = patch_ctx or patches.PatchContext()
        pctx.extras.update(text_tokens=length, image_tokens=n, reference_tokens=r, grid=tuple(grid))
        joint = patches.point(f"{PATCH_NAME}.pre_blocks", joint, pctx)
        joint = patches.run_blocks(PATCH_NAME, joint, pctx, self.blocks, lambda block, x, i: block(x, temb_mod, rope, mask))
        return self.last(joint[:, length:length + n], temb)

    @staticmethod
    def joint_mask(valid: torch.Tensor | None, b: int, length: int, n: int, r: int, spans: list[tuple[int, float]] | None,
                   dtype: torch.dtype, device: torch.device) -> torch.Tensor | None:
        """The joint sequence's attention mask: padded text keys off (boolean `[B, 1, 1, S]`); with a reference boost an
        additive `[B or 1, 1, S, S]` mask that also adds log(boost) from the target's queries to that reference's keys."""
        if all(bst == 1.0 for _s, bst in spans or []):
            if valid is None:
                return None
            return torch.cat([valid, valid.new_ones(b, n + r)], dim=1)[:, None, None, :]
        from graft_core.families.krea2.edit import log_boost

        total = length + n + r
        bias = torch.zeros(1 if valid is None else b, 1, total, total, dtype=dtype, device=device)
        start = length + n
        for size, bst in spans or []:
            if bst != 1.0:
                bias[:, :, length:length + n, start:start + size] = log_boost(bst)
            start += size
        if valid is not None:
            bias[:, :, :, :length].masked_fill_(~valid[:, None, None, :], torch.finfo(dtype).min)
        return bias
