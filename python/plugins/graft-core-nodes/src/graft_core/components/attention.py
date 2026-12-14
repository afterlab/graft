"""The one attention call site every network uses (seam SM17): `attention(q, k, v, ...)`. Its only backend is
PyTorch's scaled dot-product attention, called exactly as a network would call it, so routing a network through it
changes no output bit; backends (SageAttention, flash, xformers) are the SPD lane's. Encoders built from transformers
classes take `attn_implementation=hf_impl()`.

Call-site hook (guiders, `sampling/ext/guiders`): `set_hook(hook)` installs, for the current thread, a function that
every call goes through, `hook(q, k, v, mask=, causal=, scale=, run=)` with the tensors in `[B, H, S, D]` and `run(q, k,
v, mask, causal, scale)` the backend call; it returns the output in `[B, H, Sq, D]`. Without a hook the backend is called
directly, exactly as before.
"""

from __future__ import annotations

import threading
from typing import Literal

import torch
import torch.nn.functional as F


_local = threading.local()


def set_hook(hook):
    """Install the call-site hook for this thread (None removes it); returns the previous one."""
    previous = getattr(_local, "hook", None)
    _local.hook = hook
    return previous


def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None, causal: bool, scale: float | None) -> torch.Tensor:
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, scale=scale)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, mask: torch.Tensor | None = None, causal: bool = False,
              scale: float | None = None, layout: Literal["bhsd", "bshd"] = "bhsd") -> torch.Tensor:
    """Attention over `[B, H, S, D]` tensors (`layout="bshd"`: `[B, S, H, D]` in and out); `mask` is a boolean or
    additive mask broadcastable to `[B, H, Sq, Sk]`."""
    if layout == "bshd":
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    hook = getattr(_local, "hook", None)
    if hook is None:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, scale=scale)
    else:
        out = hook(q, k, v, mask=mask, causal=causal, scale=scale, run=_sdpa)
    return out.transpose(1, 2) if layout == "bshd" else out


def hf_impl() -> str:
    """The transformers `attn_implementation` matching this call site's backend."""
    return "sdpa"
