"""The Overtone networks: a 2-D convolutional U-Net over the compressed Mid/Side spectrogram with an axial transformer
bottleneck (attention over frequency bands, then over time), in two sizes.

`base` (30.8M) splits the bottleneck in two scales, 0 to 9 kHz in tokens of 2 bins and 9 to 24 kHz in tokens of 8 bins of the
256-bin level, and has a gate that decides how much of the input passes straight through; `small` (18.7M) has 32 equal bands and
one more level. The tensor names are the release's, so the safetensors files load as they are.

Adapted from fakerybakery/overtone (Apache-2.0), overtone/blocks.py and overtone/models.py; see SOURCE.md.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Config:
    arch: str  # "base" or "small"
    dim: int
    depth: int
    num_heads: int
    ffn_dim: int
    t_emb_dim: int = 256
    in_channels: int = 4
    c1: int = 64  # base: channels of the two convolutional levels
    c2: int = 128
    low_split_256: int = 96  # base: bins (of 256) in the low-frequency scale
    use_gate: bool = True  # base: the gate head
    base_ch: int = 48  # small: channels of the first level (then x2, x4)
    time_window: tuple[int, int] | None = None  # (past, future) frames of the time attention, None = all

    def to_json(self) -> dict:
        d = asdict(self)
        d["time_window"] = list(self.time_window) if self.time_window else None
        return d

    @classmethod
    def from_json(cls, d: dict) -> "Config":
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if d.get("time_window") is not None:
            d["time_window"] = tuple(d["time_window"])
        return cls(**d)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


class TimestepEmbedder(nn.Module):
    def __init__(self, out_dim: int, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


def rope_cache(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    freqs = torch.outer(torch.arange(seq_len, device=device, dtype=torch.float32), inv_freq)
    return freqs.cos().to(dtype).view(1, 1, seq_len, half), freqs.sin().to(dtype).view(1, 1, seq_len, half)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def window_mask(seq_len: int, past: int, future: int, device: torch.device) -> torch.Tensor:
    idx = torch.arange(seq_len, device=device)
    diff = idx.unsqueeze(0) - idx.unsqueeze(1)
    return ((diff >= -past) & (diff <= future)).view(1, 1, seq_len, seq_len)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, rope: bool) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"width {dim} is not a multiple of {heads} heads")
        self.heads, self.head_dim, self.rope = heads, dim // heads, rope
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None = None, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, self.head_dim).unbind(dim=2)
        q, k, v = self.q_norm(q).transpose(1, 2), self.k_norm(k).transpose(1, 2), v.transpose(1, 2)
        if self.rope and rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(out.transpose(1, 2).reshape(b, n, d))


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class AxialBlock(nn.Module):
    """Attention over the frequency bands, attention over time (rotary), SwiGLU; each gated and modulated by the timestep."""

    def __init__(self, dim: int, heads: int, ffn: int, t_dim: int) -> None:
        super().__init__()
        self.norm_f = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn_f = Attention(dim, heads, rope=False)
        self.norm_t = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn_t = Attention(dim, heads, rope=True)
        self.norm_mlp = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = SwiGLU(dim, ffn)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(t_dim, dim * 9))

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, rope_t: tuple[torch.Tensor, torch.Tensor], time_mask: torch.Tensor | None) -> torch.Tensor:
        b, k, t, d = x.shape
        sh_f, sc_f, g_f, sh_t, sc_t, g_t, sh_m, sc_m, g_m = self.adaLN(t_emb).view(b, 1, 1, 9, d).unbind(dim=3)
        h = modulate(self.norm_f(x), sh_f, sc_f).permute(0, 2, 1, 3).reshape(b * t, k, d)
        x = x + g_f * self.attn_f(h).view(b, t, k, d).permute(0, 2, 1, 3)
        h = modulate(self.norm_t(x), sh_t, sc_t).reshape(b * k, t, d)
        x = x + g_t * self.attn_t(h, rope=rope_t, mask=time_mask).view(b, k, t, d)
        return x + g_m * self.mlp(modulate(self.norm_mlp(x), sh_m, sc_m))


class FiLMRes(nn.Module):
    """Two 3x3 convolutions with GroupNorm and a timestep scale and shift between them, and a skip."""

    def __init__(self, cin: int, cout: int, t_dim: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, cin), cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(groups, cout), cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.film = nn.Sequential(nn.SiLU(), nn.Linear(t_dim, cout * 2))
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        sh, sc = self.film(t_emb).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + sc) + sh
        return self.skip(x) + self.conv2(F.silu(h))


def _up(x: torch.Tensor, factor: int) -> torch.Tensor:
    return F.interpolate(x, scale_factor=(factor, 1), mode="nearest")


class _Net(nn.Module):
    def _bottleneck(self, tokens: torch.Tensor, t_emb: torch.Tensor, frames: int) -> torch.Tensor:
        cfg = self.cfg
        rope_t = rope_cache(frames, cfg.dim // cfg.num_heads, tokens.device, tokens.dtype)
        mask = window_mask(frames, *cfg.time_window, tokens.device) if cfg.time_window is not None else None
        for block in self.blocks:
            tokens = block(tokens, t_emb, rope_t, mask)
        return self.bot_norm(tokens).permute(0, 3, 1, 2)


class DualScaleNet(_Net):
    """`base`: the bottleneck reads 0-9 kHz and 9-24 kHz at two resolutions."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        c1, c2, d, t = cfg.c1, cfg.c2, cfg.dim, cfg.t_emb_dim
        self.low_split = cfg.low_split_256
        self.n_low_tok = self.low_split // 2
        self.n_tok = self.n_low_tok + (256 - self.low_split) // 8
        self.t_embedder = TimestepEmbedder(t)
        self.stem = nn.Conv2d(cfg.in_channels * 2, c1, 3, padding=1)
        self.enc1a, self.enc1b = FiLMRes(c1, c1, t), FiLMRes(c1, c1, t)
        self.down1 = nn.Conv2d(c1, c2, (4, 3), stride=(4, 1), padding=(0, 1))
        self.enc2a, self.enc2b = FiLMRes(c2, c2, t), FiLMRes(c2, c2, t)
        self.down_low = nn.Conv2d(c2, d, (2, 3), stride=(2, 1), padding=(0, 1))
        self.down_hi = nn.Conv2d(c2, d, (8, 3), stride=(8, 1), padding=(0, 1))
        self.freq_pos = nn.Parameter(torch.zeros(1, self.n_tok, 1, d))
        self.blocks = nn.ModuleList(AxialBlock(d, cfg.num_heads, cfg.ffn_dim, t) for _ in range(cfg.depth))
        self.bot_norm = nn.LayerNorm(d)
        self.up_low = nn.Conv2d(d, c2, 3, padding=1)
        self.up_hi = nn.Conv2d(d, c2, 3, padding=1)
        self.dec2a, self.dec2b = FiLMRes(c2 * 2, c2, t), FiLMRes(c2, c2, t)
        self.up1 = nn.Conv2d(c2, c1, 3, padding=1)
        self.dec1a, self.dec1b = FiLMRes(c1 * 2, c1, t), FiLMRes(c1, c1, t)
        self.head_norm = nn.GroupNorm(8, c1)
        self.head = nn.Conv2d(c1, cfg.in_channels, 3, padding=1)
        self.gate_head = nn.Conv2d(c1, 2, 3, padding=1) if cfg.use_gate else None

    def forward(self, x_t: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        frames = x_t.shape[-1]
        t_emb = self.t_embedder(t)
        s1 = self.enc1b(self.enc1a(self.stem(torch.cat([x_t, y], dim=1)), t_emb), t_emb)
        s2 = self.enc2b(self.enc2a(self.down1(s1), t_emb), t_emb)
        b = torch.cat([self.down_low(s2[:, :, : self.low_split]), self.down_hi(s2[:, :, self.low_split :])], dim=2)
        b = self._bottleneck(b.permute(0, 2, 3, 1) + self.freq_pos, t_emb, frames)
        u2 = torch.cat([self.up_low(_up(b[:, :, : self.n_low_tok], 2)), self.up_hi(_up(b[:, :, self.n_low_tok :], 8))], dim=2)
        d2 = self.dec2b(self.dec2a(torch.cat([u2, s2], dim=1), t_emb), t_emb)
        d1 = self.dec1b(self.dec1a(torch.cat([self.up1(_up(d2, 4)), s1], dim=1), t_emb), t_emb)
        h = F.silu(self.head_norm(d1))
        delta = self.head(h)
        if self.gate_head is None:
            return y + delta
        gate = torch.sigmoid(self.gate_head(h))
        return torch.stack([gate[:, 0], gate[:, 0], gate[:, 1], gate[:, 1]], dim=1) * y + delta


class UniformNet(_Net):
    """`small`: three convolutional levels and a bottleneck of 32 equal bands."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        c1 = cfg.base_ch
        c2, c3, d, t = c1 * 2, c1 * 4, cfg.dim, cfg.t_emb_dim
        self.t_embedder = TimestepEmbedder(t)
        self.stem = nn.Conv2d(cfg.in_channels * 2, c1, 3, padding=1)
        self.enc1 = FiLMRes(c1, c1, t)
        self.down1 = nn.Conv2d(c1, c2, (4, 3), stride=(4, 1), padding=(0, 1))
        self.enc2 = FiLMRes(c2, c2, t)
        self.down2 = nn.Conv2d(c2, c3, (4, 3), stride=(4, 1), padding=(0, 1))
        self.enc3 = FiLMRes(c3, c3, t)
        self.down3 = nn.Conv2d(c3, d, (2, 3), stride=(2, 1), padding=(0, 1))
        self.freq_pos = nn.Parameter(torch.zeros(1, 32, 1, d))
        self.blocks = nn.ModuleList(AxialBlock(d, cfg.num_heads, cfg.ffn_dim, t) for _ in range(cfg.depth))
        self.bot_norm = nn.LayerNorm(d)
        self.up3 = nn.Conv2d(d, c3, 3, padding=1)
        self.dec3 = FiLMRes(c3 * 2, c3, t)
        self.up2 = nn.Conv2d(c3, c2, 3, padding=1)
        self.dec2 = FiLMRes(c2 * 2, c2, t)
        self.up1 = nn.Conv2d(c2, c1, 3, padding=1)
        self.dec1 = FiLMRes(c1 * 2, c1, t)
        self.head_norm = nn.GroupNorm(8, c1)
        self.head = nn.Conv2d(c1, cfg.in_channels, 3, padding=1)

    def forward(self, x_t: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        frames = x_t.shape[-1]
        t_emb = self.t_embedder(t)
        s1 = self.enc1(self.stem(torch.cat([x_t, y], dim=1)), t_emb)
        s2 = self.enc2(self.down1(s1), t_emb)
        s3 = self.enc3(self.down2(s2), t_emb)
        b = self._bottleneck(self.down3(s3).permute(0, 2, 3, 1) + self.freq_pos, t_emb, frames)
        d3 = self.dec3(torch.cat([self.up3(_up(b, 2)), s3], dim=1), t_emb)
        d2 = self.dec2(torch.cat([self.up2(_up(d3, 4)), s2], dim=1), t_emb)
        d1 = self.dec1(torch.cat([self.up1(_up(d2, 4)), s1], dim=1), t_emb)
        return y + self.head(F.silu(self.head_norm(d1)))


def build(cfg: Config) -> nn.Module:
    return DualScaleNet(cfg) if cfg.arch == "base" else UniformNet(cfg)
