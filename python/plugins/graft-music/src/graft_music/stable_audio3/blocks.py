"""Transformer blocks shared by the Stable Audio 3 DiT and the SAME autoencoder.

Re-expressed from Stability-AI/stable-audio-3 (MIT, `stable_audio_3/models/transformer.py`): the same tensor names, only the
paths the released models use (RMS / dynamic-tanh norms, plain or differential attention with rotary positions, optional
cross attention, GLU feed-forward with SiLU or sine gate, adaLN-style global conditioning, local additive conditioning).
Attention goes through Graft's shared attention(); a key padding mask is a true mask (what upstream's flash varlen path
computes), a sliding window runs in chunks with a key halo (upstream's no-flash fallback) so the mask stays small.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention

ROPE_BASE = 10000.0
WINDOW_CHUNK = 1024


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, x.shape[-1:], weight=self.gamma.to(x.dtype), eps=self.eps)


class DynamicTanh(nn.Module):
    def __init__(self, dim: int, init_alpha: float = 4.0) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1) * init_alpha)
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gamma.to(x.dtype) * torch.tanh(self.alpha.to(x.dtype) * x) + self.beta.to(x.dtype)


def rotary_freqs(n: int, rot_dim: int, device: torch.device) -> torch.Tensor:
    """`[n, rot_dim]` angles (float32, the half-width table repeated), as upstream's RotaryEmbedding."""
    inv = 1.0 / (ROPE_BASE ** (torch.arange(0, rot_dim, 2, device=device).float() / rot_dim))
    f = torch.einsum("i,j->ij", torch.arange(n, device=device).float(), inv)
    return torch.cat((f, f), dim=-1)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def apply_rotary(t: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Rotate the first `freqs.shape[-1]` features of `t` (`[..., n, d]`); float32 maths, result in t's dtype."""
    rot = freqs.shape[-1]
    dt = t.dtype
    t32 = t.float()
    head, rest = t32[..., :rot], t32[..., rot:]
    head = head * freqs.cos() + _rotate_half(head) * freqs.sin()
    return torch.cat((head, rest), dim=-1).to(dt)


def _band_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, left: int, right: int) -> torch.Tensor:
    """Attention where query i sees keys i-left .. i+right, in query chunks with a key halo."""
    n = q.shape[2]
    outs = []
    for s in range(0, n, WINDOW_CHUNK):
        e = min(s + WINDOW_CHUNK, n)
        ks, ke = max(0, s - left), min(n, e + right)
        qi = torch.arange(s, e, device=q.device)
        ki = torch.arange(ks, ke, device=q.device)
        delta = ki[None, :] - qi[:, None]
        ok = (delta >= -left) & (delta <= right)
        outs.append(attention(q[:, :, s:e], k[:, :, ks:ke], v[:, :, ks:ke], mask=ok))
    return torch.cat(outs, dim=2)


class Attention(nn.Module):
    """Self attention (fused `to_qkv`) or cross attention (`to_q`, `to_kv`), plain or differential (two softmax maps
    subtracted), with a per-head norm on queries and keys."""

    def __init__(self, dim: int, dim_heads: int = 64, dim_context: int | None = None, differential: bool = False,
                 qk_norm: str = "rms", qk_eps: float = 1e-6) -> None:
        super().__init__()
        self.dim, self.dim_heads, self.differential = dim, dim_heads, differential
        kv_dim = dim_context if dim_context is not None else dim
        self.heads, self.kv_heads = dim // dim_heads, kv_dim // dim_heads
        self.cross = dim_context is not None
        if self.cross:
            self.to_q = nn.Linear(dim, dim * (2 if differential else 1), bias=False)
            self.to_kv = nn.Linear(kv_dim, kv_dim * (3 if differential else 2), bias=False)
        else:
            self.to_qkv = nn.Linear(dim, dim * (5 if differential else 3), bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)
        if qk_norm == "dyt":
            self.q_norm, self.k_norm = DynamicTanh(dim_heads), DynamicTanh(dim_heads)
        else:
            self.q_norm, self.k_norm = RMSNorm(dim_heads, qk_eps), RMSNorm(dim_heads, qk_eps)

    def _heads(self, t: torch.Tensor, h: int) -> torch.Tensor:
        b, n, _ = t.shape
        return t.view(b, n, h, self.dim_heads).transpose(1, 2)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None, freqs: torch.Tensor | None = None,
                key_mask: torch.Tensor | None = None, window: tuple[int, int] | None = None) -> torch.Tensor:
        h, kvh = self.heads, self.kv_heads
        if self.cross:
            ctx = context if context is not None else x
            if self.differential:
                q, qd = self.to_q(x).chunk(2, dim=-1)
                k, kd, v = self.to_kv(ctx).chunk(3, dim=-1)
            else:
                q, qd = self.to_q(x), None
                k, v = self.to_kv(ctx).chunk(2, dim=-1)
                kd = None
            q, k, v = self._heads(q, h), self._heads(k, kvh), self._heads(v, kvh)
            qd = self._heads(qd, h) if qd is not None else None
            kd = self._heads(kd, kvh) if kd is not None else None
        elif self.differential:
            q, k, v, qd, kd = self.to_qkv(x).chunk(5, dim=-1)
            q, k, v, qd, kd = (self._heads(t, h) for t in (q, k, v, qd, kd))
        else:
            q, k, v = (self._heads(t, h) for t in self.to_qkv(x).chunk(3, dim=-1))
            qd = kd = None

        def prep(a: torch.Tensor, norm: nn.Module) -> torch.Tensor:
            a = norm(a)
            return apply_rotary(a, freqs) if freqs is not None else a

        q, k = prep(q, self.q_norm), prep(k, self.k_norm)
        if qd is not None:
            qd, kd = prep(qd, self.q_norm), prep(kd, self.k_norm)
        if kvh != h:
            rep = h // kvh
            k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
            kd = kd.repeat_interleave(rep, 1) if kd is not None else None

        mask = key_mask[:, None, None, :] if key_mask is not None else None

        def attend(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            if window is not None:
                if mask is not None:
                    raise ValueError("a key mask and a sliding window are not combined")
                return _band_attention(a, b, v, window[0], window[1])
            return attention(a, b, v, mask=mask)

        out = attend(q, k)
        if qd is not None:
            out = out - attend(qd, kd)
        out = out.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.dim)
        return self.to_out(out)


class GLU(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, sine: bool) -> None:
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)
        self.sine = sine

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * (torch.sin(math.pi * gate) if self.sine else F.silu(gate))


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: float = 4, sine: bool = False) -> None:
        super().__init__()
        inner = int(dim * mult)
        self.ff = nn.Sequential(GLU(dim, inner, sine), nn.Identity(), nn.Linear(inner, dim), nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(x)


class TransformerBlock(nn.Module):
    """Pre-norm block: self attention, optional cross attention, optional local additive conditioning, feed-forward.
    With `global_cond` (adaLN style) the branches are scaled, shifted and gated by a vector per sample."""

    def __init__(self, dim: int, dim_heads: int = 64, cross_dim: int | None = None, global_cond: bool = False,
                 local_dim: int | None = None, norm: str = "rms", differential: bool = False, qk_norm: str = "rms",
                 qk_eps: float = 1e-6, norm_eps: float = 1e-5, ff_mult: float = 4, sine: bool = False, rope: bool = False) -> None:
        super().__init__()
        self.dim, self.cross = dim, cross_dim is not None
        dim_heads = min(dim_heads, dim)
        make = (lambda: DynamicTanh(dim)) if norm == "dyt" else (lambda: RMSNorm(dim, norm_eps))
        self.pre_norm = make()
        self.self_attn = Attention(dim, dim_heads, differential=differential, qk_norm=qk_norm, qk_eps=qk_eps)
        if self.cross:
            self.cross_attend_norm = make()
            self.cross_attn = Attention(dim, dim_heads, dim_context=cross_dim, differential=differential, qk_norm=qk_norm, qk_eps=qk_eps)
        self.ff_norm = make()
        self.ff = FeedForward(dim, ff_mult, sine)
        self.rot_dim = dim_heads // 2 if rope else 0  # rotary width of the SAME blocks (own table, half the head)
        if global_cond:
            self.to_scale_shift_gate = nn.Parameter(torch.zeros(6 * dim))
        self.use_global = global_cond
        if local_dim is not None:
            self.to_local_embed = nn.Sequential(nn.Linear(local_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None, global_cond: torch.Tensor | None = None,
                local: torch.Tensor | None = None, freqs: torch.Tensor | None = None, key_mask: torch.Tensor | None = None,
                window: tuple[int, int] | None = None) -> torch.Tensor:
        if freqs is None and self.rot_dim:
            freqs = rotary_freqs(x.shape[-2], self.rot_dim, x.device)
        adaln = self.use_global and global_cond is not None
        if adaln:
            ss, sh, gs, sf, hf, gf = (self.to_scale_shift_gate + global_cond).unsqueeze(1).chunk(6, dim=-1)
            h = self.pre_norm(x) * (1 + ss) + sh
            x = x + self.self_attn(h, freqs=freqs, key_mask=key_mask, window=window) * torch.sigmoid(1 - gs)
        else:
            x = x + self.self_attn(self.pre_norm(x), freqs=freqs, key_mask=key_mask, window=window)
        if self.cross and context is not None:
            x = x + self.cross_attn(self.cross_attend_norm(x), context=context)
        if local is not None and hasattr(self, "to_local_embed"):
            emb = self.to_local_embed(local)
            pad = x.shape[-2] - emb.shape[-2]
            x = x + (F.pad(emb, (0, 0, pad, 0)) if pad > 0 else emb[:, -x.shape[-2]:])
        if adaln:
            x = x + self.ff(self.ff_norm(x) * (1 + sf) + hf) * torch.sigmoid(1 - gf)
        else:
            x = x + self.ff(self.ff_norm(x))
        return x
