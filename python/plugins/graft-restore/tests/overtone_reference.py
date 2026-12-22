"""The release's own code of Overtone, kept as the reference the tests compare our network and signal path with.

Verbatim from fakerybakery/overtone @ 61fa5b7069d7b17a7230debda6c37b4e92a8534e (Apache-2.0; the licence is LICENSE-overtone in the pack):
overtone/blocks.py, overtone/spectral.py, overtone/models.py and the `Overtone.enhance` method of overtone/inference.py (a free function
here, running on the CPU in float32: `self` is a namespace with `model`, `device` and `dtype`). Only the imports between the files are removed.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- overtone/blocks.py ----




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
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().to(dtype).view(1, 1, seq_len, half)
    sin = freqs.sin().to(dtype).view(1, 1, seq_len, half)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def build_local_window_mask(
    seq_len: int,
    past: int,
    future: int,
    device: torch.device,
) -> torch.Tensor:
    idx = torch.arange(seq_len, device=device)
    diff = idx.unsqueeze(0) - idx.unsqueeze(1)
    mask = (diff >= -past) & (diff <= future)
    return mask.view(1, 1, seq_len, seq_len)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


class MultiHeadAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, use_rope: bool = False) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_rope = use_rope
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        if self.use_rope and rope is not None:
            cos, sin = rope
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class AxialDiTBlock(nn.Module):
    """Frequency attention -> time attention (1D RoPE) -> SwiGLU FFN with AdaLN-Zero."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, t_emb_dim: int) -> None:
        super().__init__()
        self.norm_f = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn_f = MultiHeadAttention(dim, num_heads, use_rope=False)

        self.norm_t = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn_t = MultiHeadAttention(dim, num_heads, use_rope=True)

        self.norm_mlp = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = SwiGLUFFN(dim, ffn_dim)

        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(t_emb_dim, dim * 9),
        )
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        rope_t: tuple[torch.Tensor, torch.Tensor],
        time_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, K, T, D = x.shape
        mods = self.adaLN(t_emb).view(B, 1, 1, 9, D).unbind(dim=3)
        sh_f, sc_f, g_f, sh_t, sc_t, g_t, sh_m, sc_m, g_m = mods

        h = modulate(self.norm_f(x), sh_f, sc_f)
        h_f = h.permute(0, 2, 1, 3).reshape(B * T, K, D)
        h_f = self.attn_f(h_f).view(B, T, K, D).permute(0, 2, 1, 3)
        x = x + g_f * h_f

        h = modulate(self.norm_t(x), sh_t, sc_t)
        h_t = h.reshape(B * K, T, D)
        h_t = self.attn_t(h_t, rope=rope_t, attn_mask=time_mask).view(B, K, T, D)
        x = x + g_t * h_t

        h = modulate(self.norm_mlp(x), sh_m, sc_m)
        x = x + g_m * self.mlp(h)
        return x


class FiLMResBlock2D(nn.Module):
    """2D residual block with GroupNorm, SiLU, and FiLM timestep conditioning."""

    def __init__(self, in_ch: int, out_ch: int, t_emb_dim: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.film = nn.Sequential(nn.SiLU(), nn.Linear(t_emb_dim, out_ch * 2))
        nn.init.zeros_(self.film[1].weight)
        nn.init.zeros_(self.film[1].bias)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        sh, sc = self.film(t_emb).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + sc) + sh
        h = self.conv2(F.silu(h))
        return self.skip(x) + h


# ---- overtone/spectral.py ----



SAMPLE_RATE = 48000
N_FFT = 2048
HOP_LENGTH = 512
WIN_LENGTH = 2048
N_FREQ_FULL = N_FFT // 2 + 1  # 1025
N_FREQ = 1024  # Drops Nyquist bin (24 kHz) for power-of-2 conv strides
SQRT2_INV = 1.0 / math.sqrt(2.0)


def rms_normalize(
    wav: torch.Tensor,
    target_rms: float = 0.1,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize stereo waveform to target RMS; divide by returned gain to restore scale."""
    rms = torch.sqrt(torch.mean(wav.float() ** 2, dim=(-2, -1), keepdim=True)).clamp(min=eps)
    gain = target_rms / rms
    return wav * gain, gain


def build_sigma_envelope(
    n_freq: int = N_FREQ,
    sigma_low: float = 0.28,
    sigma_high: float = 0.08,
) -> torch.Tensor:
    """Frequency-decaying prior noise envelope for complex STFT flow matching."""
    freqs = torch.linspace(0.0, SAMPLE_RATE / 2.0, n_freq)
    frac = (freqs / (SAMPLE_RATE / 2.0)).clamp(0.0, 1.0)
    env = sigma_high + (sigma_low - sigma_high) * (1.0 - frac).pow(1.5)
    return env.view(1, 1, n_freq, 1)


class CubicSpectralTransform(nn.Module):
    """Exact-invertible 48 kHz stereo M/S c=1/3 compressed complex STFT.

    Forward: Z_c = Z * (|Z| + eps)^(-2/3)  (|Z_c| = |Z|^(1/3))
    Inverse: Z   = Z_c * |Z_c|^2
    """

    def __init__(
        self,
        n_fft: int = N_FFT,
        hop_length: int = HOP_LENGTH,
        win_length: int = WIN_LENGTH,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.eps = eps
        self.register_buffer("window", torch.hann_window(win_length))
        self.register_buffer("sigma_env", build_sigma_envelope(N_FREQ))

    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """[B, 2, N] -> [B, 4, 1024, T] float32 (M_r, M_i, S_r, S_i)."""
        wav_f = wav.float()
        B, C, N = wav_f.shape
        if C != 2:
            raise ValueError(f"Expected stereo waveform [B, 2, N], got shape {tuple(wav_f.shape)}")

        mid = (wav_f[:, 0] + wav_f[:, 1]) * SQRT2_INV
        side = (wav_f[:, 0] - wav_f[:, 1]) * SQRT2_INV
        ms = torch.stack([mid, side], dim=1).reshape(B * 2, N)

        stft = torch.stft(
            ms,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        stft = stft[:, :N_FREQ, :].view(B, 2, N_FREQ, -1)

        mag = torch.abs(stft)
        z_c = stft * (mag + self.eps).pow(-2.0 / 3.0)
        return torch.stack([z_c[:, 0].real, z_c[:, 0].imag, z_c[:, 1].real, z_c[:, 1].imag], dim=1)

    def decode(self, spec: torch.Tensor, length: int | None = None) -> torch.Tensor:
        """[B, 4, 1024, T] -> [B, 2, N] float32."""
        spec_f = spec.float().clamp(-12.0, 12.0)
        B, C, F_bins, T = spec_f.shape
        if C != 4 or F_bins != N_FREQ:
            raise ValueError(f"Expected [B, 4, {N_FREQ}, T], got shape {tuple(spec_f.shape)}")

        z_m = torch.complex(spec_f[:, 0], spec_f[:, 1])
        z_s = torch.complex(spec_f[:, 2], spec_f[:, 3])
        z_c = torch.stack([z_m, z_s], dim=1)

        mag_sq = z_c.real.pow(2) + z_c.imag.pow(2)
        stft = z_c * mag_sq

        nyq = torch.zeros(B, 2, 1, T, device=spec_f.device, dtype=stft.dtype)
        stft_full = torch.cat([stft, nyq], dim=2).reshape(B * 2, N_FREQ_FULL, T)

        ms = torch.istft(
            stft_full,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            length=length,
        ).view(B, 2, -1)

        left = (ms[:, 0] + ms[:, 1]) * SQRT2_INV
        right = (ms[:, 0] - ms[:, 1]) * SQRT2_INV
        return torch.stack([left, right], dim=1)


# ---- overtone/models.py ----






@dataclass
class BaseConfig:
    arch: str = "base"
    c1: int = 64
    c2: int = 128
    dim: int = 384
    depth: int = 8
    num_heads: int = 6
    ffn_dim: int = 1024
    t_emb_dim: int = 256
    in_channels: int = 4
    low_split_256: int = 96
    use_gate: bool = True
    time_window: tuple[int, int] | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["time_window"] is not None:
            d["time_window"] = list(d["time_window"])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "BaseConfig":
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if d.get("time_window") is not None:
            d["time_window"] = tuple(d["time_window"])
        return cls(**d)


@dataclass
class SmallConfig:
    arch: str = "small"
    base_ch: int = 48
    dim: int = 320
    depth: int = 6
    num_heads: int = 5
    ffn_dim: int = 896
    t_emb_dim: int = 256
    in_channels: int = 4
    time_window: tuple[int, int] | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["time_window"] is not None:
            d["time_window"] = list(d["time_window"])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SmallConfig":
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if d.get("time_window") is not None:
            d["time_window"] = tuple(d["time_window"])
        return cls(**d)


class DualScaleConvAxialDiT(nn.Module):
    """2D Conv U-Net with a dual-scale (0-9 kHz / 9-24 kHz) Axial DiT bottleneck."""

    def __init__(self, cfg: BaseConfig) -> None:
        super().__init__()
        self.cfg = cfg
        c1, c2, d = cfg.c1, cfg.c2, cfg.dim
        self.low_split = cfg.low_split_256
        self.hi_bins = 256 - self.low_split
        self.n_low_tok = self.low_split // 2
        self.n_hi_tok = self.hi_bins // 8
        self.n_tok = self.n_low_tok + self.n_hi_tok

        self.t_embedder = TimestepEmbedder(cfg.t_emb_dim)

        self.stem = nn.Conv2d(cfg.in_channels * 2, c1, kernel_size=3, padding=1)
        self.enc1a = FiLMResBlock2D(c1, c1, cfg.t_emb_dim)
        self.enc1b = FiLMResBlock2D(c1, c1, cfg.t_emb_dim)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=(4, 3), stride=(4, 1), padding=(0, 1))

        self.enc2a = FiLMResBlock2D(c2, c2, cfg.t_emb_dim)
        self.enc2b = FiLMResBlock2D(c2, c2, cfg.t_emb_dim)

        self.down_low = nn.Conv2d(c2, d, kernel_size=(2, 3), stride=(2, 1), padding=(0, 1))
        self.down_hi = nn.Conv2d(c2, d, kernel_size=(8, 3), stride=(8, 1), padding=(0, 1))

        self.freq_pos = nn.Parameter(torch.randn(1, self.n_tok, 1, d) * 0.02)
        self.blocks = nn.ModuleList(
            [AxialDiTBlock(d, cfg.num_heads, cfg.ffn_dim, cfg.t_emb_dim) for _ in range(cfg.depth)]
        )
        self.bot_norm = nn.LayerNorm(d)

        self.up_low = nn.Conv2d(d, c2, kernel_size=3, padding=1)
        self.up_hi = nn.Conv2d(d, c2, kernel_size=3, padding=1)
        self.dec2a = FiLMResBlock2D(c2 * 2, c2, cfg.t_emb_dim)
        self.dec2b = FiLMResBlock2D(c2, c2, cfg.t_emb_dim)

        self.up1 = nn.Conv2d(c2, c1, kernel_size=3, padding=1)
        self.dec1a = FiLMResBlock2D(c1 * 2, c1, cfg.t_emb_dim)
        self.dec1b = FiLMResBlock2D(c1, c1, cfg.t_emb_dim)

        self.head_norm = nn.GroupNorm(8, c1)
        self.head = nn.Conv2d(c1, cfg.in_channels, kernel_size=3, padding=1)

        self.gate_head: nn.Conv2d | None = None
        if cfg.use_gate:
            self.gate_head = nn.Conv2d(c1, 2, kernel_size=3, padding=1)

    def forward(self, x_t: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        _, _, _, T = x_t.shape
        t_emb = self.t_embedder(t)

        h = self.stem(torch.cat([x_t, y], dim=1))
        s1 = self.enc1b(self.enc1a(h, t_emb), t_emb)
        s2 = self.enc2b(self.enc2a(self.down1(s1), t_emb), t_emb)

        b_low = self.down_low(s2[:, :, : self.low_split, :])
        b_hi = self.down_hi(s2[:, :, self.low_split :, :])
        b = torch.cat([b_low, b_hi], dim=2)

        tokens = b.permute(0, 2, 3, 1) + self.freq_pos
        rope_t = build_rope_cache(T, self.cfg.dim // self.cfg.num_heads, x_t.device, tokens.dtype)
        time_mask = None
        if self.cfg.time_window is not None:
            time_mask = build_local_window_mask(T, self.cfg.time_window[0], self.cfg.time_window[1], x_t.device)

        for blk in self.blocks:
            tokens = blk(tokens, t_emb, rope_t, time_mask=time_mask)

        b = self.bot_norm(tokens).permute(0, 3, 1, 2)
        o_low = self.up_low(F.interpolate(b[:, :, : self.n_low_tok, :], scale_factor=(2, 1), mode="nearest"))
        o_hi = self.up_hi(F.interpolate(b[:, :, self.n_low_tok :, :], scale_factor=(8, 1), mode="nearest"))
        u2 = torch.cat([o_low, o_hi], dim=2)

        d2 = self.dec2b(self.dec2a(torch.cat([u2, s2], dim=1), t_emb), t_emb)
        u1 = self.up1(F.interpolate(d2, scale_factor=(4, 1), mode="nearest"))
        d1 = self.dec1b(self.dec1a(torch.cat([u1, s1], dim=1), t_emb), t_emb)

        h_out = F.silu(self.head_norm(d1))
        delta = self.head(h_out)
        if self.gate_head is not None:
            g = torch.sigmoid(self.gate_head(h_out))
            g4 = torch.stack([g[:, 0], g[:, 0], g[:, 1], g[:, 1]], dim=1)
            return g4 * y + delta
        return y + delta


class UniformConvAxialDiT(nn.Module):
    """Lightweight 2D Conv U-Net with a uniform 32-band Axial DiT bottleneck."""

    def __init__(self, cfg: SmallConfig) -> None:
        super().__init__()
        self.cfg = cfg
        c1 = cfg.base_ch
        c2 = cfg.base_ch * 2
        c3 = cfg.base_ch * 4
        d = cfg.dim

        self.t_embedder = TimestepEmbedder(cfg.t_emb_dim)

        self.stem = nn.Conv2d(cfg.in_channels * 2, c1, kernel_size=3, padding=1)
        self.enc1 = FiLMResBlock2D(c1, c1, cfg.t_emb_dim)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=(4, 3), stride=(4, 1), padding=(0, 1))

        self.enc2 = FiLMResBlock2D(c2, c2, cfg.t_emb_dim)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=(4, 3), stride=(4, 1), padding=(0, 1))

        self.enc3 = FiLMResBlock2D(c3, c3, cfg.t_emb_dim)
        self.down3 = nn.Conv2d(c3, d, kernel_size=(2, 3), stride=(2, 1), padding=(0, 1))

        self.freq_pos = nn.Parameter(torch.randn(1, 32, 1, d) * 0.02)
        self.blocks = nn.ModuleList(
            [AxialDiTBlock(d, cfg.num_heads, cfg.ffn_dim, cfg.t_emb_dim) for _ in range(cfg.depth)]
        )
        self.bot_norm = nn.LayerNorm(d)

        self.up3 = nn.Conv2d(d, c3, kernel_size=3, padding=1)
        self.dec3 = FiLMResBlock2D(c3 * 2, c3, cfg.t_emb_dim)

        self.up2 = nn.Conv2d(c3, c2, kernel_size=3, padding=1)
        self.dec2 = FiLMResBlock2D(c2 * 2, c2, cfg.t_emb_dim)

        self.up1 = nn.Conv2d(c2, c1, kernel_size=3, padding=1)
        self.dec1 = FiLMResBlock2D(c1 * 2, c1, cfg.t_emb_dim)

        self.head_norm = nn.GroupNorm(8, c1)
        self.head = nn.Conv2d(c1, cfg.in_channels, kernel_size=3, padding=1)

    def forward(self, x_t: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        _, _, _, T = x_t.shape
        t_emb = self.t_embedder(t)

        h = self.stem(torch.cat([x_t, y], dim=1))
        s1 = self.enc1(h, t_emb)
        s2 = self.enc2(self.down1(s1), t_emb)
        s3 = self.enc3(self.down2(s2), t_emb)
        b = self.down3(s3)

        tokens = b.permute(0, 2, 3, 1) + self.freq_pos
        rope_t = build_rope_cache(T, self.cfg.dim // self.cfg.num_heads, x_t.device, tokens.dtype)
        time_mask = None
        if self.cfg.time_window is not None:
            time_mask = build_local_window_mask(T, self.cfg.time_window[0], self.cfg.time_window[1], x_t.device)

        for blk in self.blocks:
            tokens = blk(tokens, t_emb, rope_t, time_mask=time_mask)

        b = self.bot_norm(tokens).permute(0, 3, 1, 2)

        u3 = self.up3(F.interpolate(b, scale_factor=(2, 1), mode="nearest"))
        d3 = self.dec3(torch.cat([u3, s3], dim=1), t_emb)

        u2 = self.up2(F.interpolate(d3, scale_factor=(4, 1), mode="nearest"))
        d2 = self.dec2(torch.cat([u2, s2], dim=1), t_emb)

        u1 = self.up1(F.interpolate(d2, scale_factor=(4, 1), mode="nearest"))
        d1 = self.dec1(torch.cat([u1, s1], dim=1), t_emb)

        return y + self.head(F.silu(self.head_norm(d1)))


class OvertoneFlowModel(nn.Module):
    """Prior-shifted flow matching inference wrapper over CubicSpectralTransform."""

    def __init__(self, cfg: BaseConfig | SmallConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.spec = CubicSpectralTransform()
        if isinstance(cfg, BaseConfig):
            self.net: nn.Module = DualScaleConvAxialDiT(cfg)
        elif isinstance(cfg, SmallConfig):
            self.net = UniformConvAxialDiT(cfg)
        else:
            raise TypeError(f"Unsupported config type: {type(cfg)}")

    def sample_prior(self, y: torch.Tensor, seed: int | None = None) -> torch.Tensor:
        if seed is not None:
            gen = torch.Generator(device=y.device).manual_seed(seed)
            eps = torch.randn(y.shape, generator=gen, device=y.device, dtype=torch.float32)
        else:
            eps = torch.randn_like(y.float())
        return y.float() + self.spec.sigma_env * eps

    @torch.inference_mode()
    def enhance_spec(
        self,
        y: torch.Tensor,
        steps: int = 2,
        solver: str = "euler",
        seed: int | None = None,
    ) -> torch.Tensor:
        B = y.shape[0]
        y_f = y.float()
        x = self.sample_prior(y_f, seed=seed)
        ts = torch.linspace(0.0, 1.0, steps + 1, device=y.device, dtype=torch.float32)

        for i in range(steps):
            t0 = ts[i]
            dt = ts[i + 1] - t0
            x1_0 = self.net(x.to(y.dtype), y, t0.expand(B)).float()
            if solver == "euler":
                if i == steps - 1:
                    x = x1_0
                else:
                    v0 = (x1_0 - x) / (1.0 - t0).clamp(min=1e-4)
                    x = x + dt * v0
            elif solver == "midpoint":
                v0 = (x1_0 - x) / (1.0 - t0).clamp(min=1e-4)
                t_mid = t0 + 0.5 * dt
                x_mid = x + 0.5 * dt * v0
                x1_mid = self.net(x_mid.to(y.dtype), y, t_mid.expand(B)).float()
                if i == steps - 1:
                    x = x1_mid
                else:
                    v_mid = (x1_mid - x_mid) / (1.0 - t_mid).clamp(min=1e-4)
                    x = x + dt * v_mid
            else:
                raise ValueError(f"Unknown solver: {solver!r} (expected 'euler' or 'midpoint')")
        return x

    @torch.inference_mode()
    def enhance_wav(
        self,
        wav: torch.Tensor,
        steps: int = 2,
        solver: str = "euler",
        seed: int | None = None,
    ) -> torch.Tensor:
        wav_norm, gain = rms_normalize(wav)
        y = self.spec.encode(wav_norm)
        x_hat = self.enhance_spec(y, steps=steps, solver=solver, seed=seed)
        out_norm = self.spec.decode(x_hat, length=wav.shape[-1])
        return out_norm / gain


# ---- overtone/inference.py: Overtone.enhance ----

@torch.inference_mode()
def release_enhance(
    self,
    wav: np.ndarray,
    steps: int = 2,
    solver: str = "euler",
    chunk_seconds: float = 2.72,
    overlap: float = 0.25,
    seed: int = 42,
) -> np.ndarray:
    """Enhance stereo [2, N] 48 kHz float32 audio with Hann overlap-add chunking."""
    if wav.ndim == 1:
        wav = np.stack([wav, wav], axis=0)
    if wav.shape[0] != 2:
        raise ValueError(f"Expected [2, N] stereo array, got shape {wav.shape}")

    wav = np.ascontiguousarray(wav, dtype=np.float32)
    N = wav.shape[1]
    chunk_frames = max(64, int(round(chunk_seconds * SAMPLE_RATE / HOP_LENGTH)))
    chunk_len = (chunk_frames - 1) * HOP_LENGTH
    hop = max(HOP_LENGTH * 8, int(chunk_len * (1.0 - overlap)))
    use_amp = self.device.type in ("cuda", "mps") and self.dtype != torch.float32

    if N <= chunk_len:
        x = torch.from_numpy(wav).unsqueeze(0).to(self.device)
        with torch.amp.autocast(self.device.type, dtype=self.dtype, enabled=use_amp):
            y = self.model.enhance_wav(x, steps=steps, solver=solver, seed=seed)
        return y[0].float().cpu().numpy()

    out = np.zeros((2, N), dtype=np.float64)
    w_sum = np.zeros((1, N), dtype=np.float64)
    fade = int(chunk_len - hop)
    win = np.ones(chunk_len, dtype=np.float64)
    if fade > 0:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade)))
        win[:fade] = ramp
        win[-fade:] = ramp[::-1]

    pos = 0
    chunk_idx = 0
    while pos < N:
        end = min(N, pos + chunk_len)
        seg = wav[:, pos:end]
        orig_l = seg.shape[1]
        if orig_l < chunk_len:
            seg = np.pad(seg, ((0, 0), (0, chunk_len - orig_l)), mode="reflect")

        x = torch.from_numpy(seg).unsqueeze(0).to(self.device)
        with torch.amp.autocast(self.device.type, dtype=self.dtype, enabled=use_amp):
            y = self.model.enhance_wav(x, steps=steps, solver=solver, seed=seed + chunk_idx)
        y_np = y[0].float().cpu().numpy()[:, :orig_l]

        w_seg = win[:orig_l].copy()
        if pos == 0:
            w_seg[:fade] = 1.0
        if end == N:
            w_seg[-min(fade, orig_l) :] = 1.0

        out[:, pos:end] += y_np * w_seg[None, :]
        w_sum[:, pos:end] += w_seg[None, :]
        if end == N:
            break
        pos += hop
        chunk_idx += 1

    return (out / np.maximum(w_sum, 1e-8)).astype(np.float32)

