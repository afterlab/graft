"""The SANA-Video 2.0 vision layer (NVlabs/Sana `diffusion/model/nets/sana_video2_blocks.py` and `sana_video2.py`, Apache-2.0):
gated linear attention in three of every four layers, gated softmax attention in the fourth, both with Wan's 3-D rotary
embedding; text cross-attention; a SwiGLU MLP; Attention Residuals over blocks of 8 layers.

The rotary phases are computed in float64 as the release does and applied in float32 (the release rotates in float64 and
casts back to the compute dtype; the two agree to the compute dtype's rounding). The linear attention has no denominator
(the release's kernel normalises the output per head with an RMS norm instead).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    """The release's `diffusion.model.norms.RMSNorm`: normalised in float32 over `dim` (-1, or -2 for the linear attention's output),
    times the weight, cast back."""

    def __init__(self, width: int, eps: float = 1e-6, dim: int = -1):
        super().__init__()
        self.eps, self.dim = eps, dim
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = [1] * x.ndim
        shape[self.dim] = -1
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(self.dim, keepdim=True) + self.eps)
        return (self.weight.view(*shape) * out).type_as(x)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


class TimestepEmbedder(nn.Module):
    """Sinusoidal features of a timestep in [0, 1000] (256 wide, cos then sin), then an MLP."""

    def __init__(self, width: int, features: int = 256):
        super().__init__()
        self.features = features
        self.mlp = nn.Sequential(nn.Linear(features, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.features // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].bias.dtype))


def rope_angles(head_dim: int, grid: tuple[int, int, int], device: torch.device | str, theta: float = 10000.0) -> torch.Tensor:
    """Wan's 3-D rotary angles of a (frames, height, width) token grid, `[N, head_dim / 2]` float64: the time axis takes
    head_dim - 2 * 2 * (head_dim // 6) channels, height and width 2 * (head_dim // 6) each (diffusers `get_1d_rotary_pos_embed`)."""
    h_dim = w_dim = 2 * (head_dim // 6)
    t_dim = head_dim - h_dim - w_dim
    f, h, w = grid

    def axis(dim: int, n: int) -> torch.Tensor:
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64, device=device)[: dim // 2] / dim))
        return torch.outer(torch.arange(n, dtype=torch.float64, device=device), freqs)

    af, ah, aw = axis(t_dim, f), axis(h_dim, h), axis(w_dim, w)
    out = torch.cat([af[:, None, None, :].expand(f, h, w, -1), ah[None, :, None, :].expand(f, h, w, -1),
                     aw[None, None, :, :].expand(f, h, w, -1)], dim=-1)
    return out.reshape(f * h * w, -1)


class Rope:
    """cos and sin `[N, head_dim / 2]` of one grid, for both layouts the attentions use: applied in float32 (float64 for a
    float64 model)."""

    def __init__(self, angles: torch.Tensor, dtype: torch.dtype = torch.float32):
        self.dtype = torch.float64 if dtype == torch.float64 else torch.float32
        self.cos, self.sin = angles.cos().to(self.dtype), angles.sin().to(self.dtype)

    def tokens_last(self, x: torch.Tensor) -> torch.Tensor:
        """`x` `[B, heads, dim, N]`: pairs (2i, 2i + 1) of the dim axis rotated by token."""
        b, h, d, n = x.shape
        xf = x.to(self.dtype).reshape(b, h, d // 2, 2, n)
        a, c = xf[:, :, :, 0], xf[:, :, :, 1]
        cos, sin = self.cos.t()[None, None], self.sin.t()[None, None]  # [1, 1, d/2, N]
        return torch.stack((a * cos - c * sin, a * sin + c * cos), dim=3).reshape(b, h, d, n).to(x.dtype)

    def tokens_first(self, x: torch.Tensor) -> torch.Tensor:
        """`x` `[B, N, heads, dim]`."""
        b, n, h, d = x.shape
        xf = x.to(self.dtype).reshape(b, n, h, d // 2, 2)
        a, c = xf[..., 0], xf[..., 1]
        cos, sin = self.cos[None, :, None], self.sin[None, :, None]  # [1, N, 1, d/2]
        return torch.stack((a * cos - c * sin, a * sin + c * cos), dim=-1).reshape(b, n, h, d).to(x.dtype)


class GatedLinearAttention(nn.Module):
    """Bidirectional gated linear attention (non-anchor layers)."""

    def __init__(self, width: int, head_dim: int):
        super().__init__()
        self.heads, self.dim = width // head_dim, head_dim
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width)
        self.q_norm, self.k_norm = RMSNorm(width, eps=1e-5), RMSNorm(width, eps=1e-5)
        self.beta_proj = nn.Linear(width, self.heads)
        self.output_gate = nn.Linear(width, width)
        self.o_norm = RMSNorm(head_dim, eps=1e-5, dim=-2)

    def forward(self, x: torch.Tensor, rope: Rope) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, c).unbind(2)
        dtype = q.dtype
        q = self.q_norm(q).transpose(-1, -2).reshape(b, self.heads, self.dim, n)
        k = self.k_norm(k).transpose(-1, -2).reshape(b, self.heads, self.dim, n)
        v = v.transpose(-1, -2).reshape(b, self.heads, self.dim, n)
        q, k = rope.tokens_last(q), rope.tokens_last(k)
        beta = torch.sigmoid(self.beta_proj(x)).transpose(1, 2).unsqueeze(2)
        kv = torch.matmul(v, (k * beta).transpose(-1, -2))
        out = self.o_norm(torch.matmul(kv, q).to(dtype))
        out = out.reshape(b, c, n).permute(0, 2, 1)
        return self.proj(out * torch.sigmoid(self.output_gate(x)))


class GatedSoftmaxAttention(nn.Module):
    """Dense anchor attention (every fourth layer) with rotary and a learned output gate."""

    def __init__(self, width: int, head_dim: int):
        super().__init__()
        self.heads, self.dim = width // head_dim, head_dim
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width)
        self.q_norm, self.k_norm = RMSNorm(width, eps=1e-5), RMSNorm(width, eps=1e-5)
        self.output_gate = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, rope: Rope) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, c).unbind(2)
        dtype = q.dtype
        q = rope.tokens_first(self.q_norm(q).reshape(b, n, self.heads, self.dim))
        k = rope.tokens_first(self.k_norm(k).reshape(b, n, self.heads, self.dim))
        v = v.reshape(b, n, self.heads, self.dim)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        out = out.transpose(1, 2).reshape(b, n, c).to(dtype)
        return self.proj(out * torch.sigmoid(self.output_gate(x)))


class CrossAttention(nn.Module):
    """Text cross-attention (the release's `MultiHeadCrossAttention` with q/k RMS norms); padded text tokens get -10000."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads, self.head_dim = heads, width // heads
        self.q_linear = nn.Linear(width, width)
        self.kv_linear = nn.Linear(width, 2 * width)
        self.proj = nn.Linear(width, width)
        self.q_norm, self.k_norm = RMSNorm(width, eps=1e-6), RMSNorm(width, eps=1e-6)

    def forward(self, x: torch.Tensor, context: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        b, n, c = x.shape
        q = self.q_norm(self.q_linear(x)).view(b, -1, self.heads, self.head_dim).transpose(1, 2)
        k, v = self.kv_linear(context).view(b, -1, 2, c).unbind(2)
        k = self.k_norm(k).view(b, -1, self.heads, self.head_dim).transpose(1, 2)
        v = v.reshape(b, -1, self.heads, self.head_dim).transpose(1, 2)
        bias = None
        if mask is not None:
            bias = ((1 - mask.to(q.dtype)) * -10000.0)[:, None, None].expand(b, self.heads, 1, -1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.proj(out.transpose(1, 2).reshape(b, -1, c))


class SwiGLU(nn.Module):
    """The feed-forward, run over the tokens in pieces of `PIECE`: each token's output is its own, and the 4 x wide buffers of a
    15 s clip at 768p (46k tokens) would take 1.4 GB each."""

    PIECE = 8192

    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(width, hidden), nn.Linear(width, hidden)
        self.down_proj = nn.Linear(hidden, width)

    def _run(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2] <= self.PIECE:
            return self._run(x)
        return torch.cat([self._run(p) for p in x.split(self.PIECE, dim=-2)], dim=-2)


class VisionBlock(nn.Module):
    """One SANA-Video 2.0 layer. `forward` runs the attention sublayer (self- and text attention), hands its delta to
    `between` (the audio layer of the same depth and the Attention Residual of the MLP input) and runs the MLP sublayer on
    what that returns, so a layer's weights are used in one call."""

    def __init__(self, width: int, heads: int, attention: str, linear_head_dim: int, softmax_head_dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.attn = (GatedLinearAttention(width, linear_head_dim) if attention == "linear" else GatedSoftmaxAttention(width, softmax_head_dim))
        self.cross_attn = CrossAttention(width, heads)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.mlp = SwiGLU(width, int(width * mlp_ratio))
        self.scale_shift_table = nn.Parameter(torch.zeros(6, width))

    def modulation(self, t0: torch.Tensor) -> tuple[torch.Tensor, ...]:
        b = t0.shape[0]
        return (self.scale_shift_table[None] + t0.reshape(b, 6, -1)).chunk(6, dim=1)

    def attention(self, hidden: torch.Tensor, y: torch.Tensor, t0: torch.Tensor, mask: torch.Tensor | None, rope: Rope) -> torch.Tensor:
        shift, scale, gate, _, _, _ = self.modulation(t0)
        delta = gate * self.attn(modulate(self.norm1(hidden), shift, scale), rope)
        return delta + self.cross_attn(hidden + delta, y, mask)

    def feed_forward(self, hidden: torch.Tensor, t0: torch.Tensor) -> torch.Tensor:
        _, _, _, shift, scale, gate = self.modulation(t0)
        return gate * self.mlp(modulate(self.norm2(hidden), shift, scale))

    def forward(self, hidden: torch.Tensor, y: torch.Tensor, t0: torch.Tensor, mask: torch.Tensor | None, rope: Rope, between) -> tuple:
        delta = self.attention(hidden, y, t0, mask, rope)
        delta, mlp_input = between(delta)
        return delta, self.feed_forward(mlp_input, t0)


def softmax_layers(depth: int, ratio: float = 0.25) -> list[int]:
    """The dense-attention anchors, spread through the network (layers 3, 7, ..., 39 of 40)."""
    count = max(1, int(depth * ratio))
    step = depth / count
    return [int((i + 1) * step) - 1 for i in range(count)]


class AttentionResidual(nn.Module):
    """Block Attention Residuals: a layer's input is a softmax over depth of the finished blocks' outputs and the running
    partial sum, keyed by their parameter-free RMS norm and one learned query per use."""

    def __init__(self, width: int):
        super().__init__()
        self.attn_proj = nn.Linear(width, 1, bias=False)
        self.mlp_proj = nn.Linear(width, 1, bias=False)
        self.final_proj = nn.Linear(width, 1, bias=False)

    @staticmethod
    def attend(query: nn.Linear, sources: list[torch.Tensor], partial: torch.Tensor | None = None) -> torch.Tensor:
        values = sources + ([partial] if partial is not None else [])
        if len(values) == 1:
            return values[0]
        stacked = torch.stack(values, dim=0)
        keys = stacked * torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        weights = F.softmax(torch.einsum("d,nbtd->nbt", query.weight.squeeze(0).to(keys.dtype), keys), dim=0)
        return torch.einsum("nbt,nbtd->btd", weights, stacked)
