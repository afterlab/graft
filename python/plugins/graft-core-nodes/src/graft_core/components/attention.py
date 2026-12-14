"""The one attention call site every network uses (seam SM17): `attention(q, k, v, ...)`. Its only backend is
PyTorch's scaled dot-product attention, called exactly as a network would call it, so routing a network through it
changes no output bit; backends (SageAttention, flash, xformers) are the SPD lane's. Encoders built from transformers
classes take `attn_implementation=hf_impl()`.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, mask: torch.Tensor | None = None, causal: bool = False,
              scale: float | None = None, layout: Literal["bhsd", "bshd"] = "bhsd") -> torch.Tensor:
    """Attention over `[B, H, S, D]` tensors (`layout="bshd"`: `[B, S, H, D]` in and out); `mask` is a boolean or
    additive mask broadcastable to `[B, H, Sq, Sk]`."""
    if layout == "bshd":
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, scale=scale)
    return out.transpose(1, 2) if layout == "bshd" else out


def hf_impl() -> str:
    """The transformers `attn_implementation` matching this call site's backend."""
    return "sdpa"
