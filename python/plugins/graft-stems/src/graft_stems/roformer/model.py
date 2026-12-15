"""BS-RoFormer and Mel-Band RoFormer.

The network layout and the computation are those of lucidrains/BS-RoFormer and ZFTurbo/Music-Source-Separation-Training (both MIT,
licences at the pack root), written as one module so that the tensor names of the released checkpoints load unchanged. Differences
from upstream: no training paths (losses, checkpointing, PoPE), no beartype/einops-layers/librosa/rotary-embedding-torch
dependencies (the mel filter bank and rotary embedding are computed here), attention goes through Graft's shared attention(), and the
optional parts the checkpoints disagree on (per-head attention gates, the transformers' output norm, the final norm) are switches
that the loader sets from the tensor names."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from graft_core.components.attention import attention

DEFAULT_FREQS_PER_BANDS = (
    (2,) * 24 + (4,) * 12 + (12,) * 8 + (24,) * 8 + (48,) * 8 + (128, 129)
)


@dataclass
class Config:
    arch: str  # "bs_roformer" | "mel_band_roformer"
    dim: int
    depth: int
    heads: int = 8
    dim_head: int = 64
    stereo: bool = True
    time_depth: int = 1
    freq_depth: int = 1
    ff_mult: int = 4
    mask_hidden_layers: int = 1  # hidden Linear+Tanh blocks of every band's mask MLP
    mlp_expansion: int = 4
    gated: bool = False  # per-head attention gates (newer checkpoints)
    norm_output: bool = False  # RMSNorm at the end of every transformer (Mel-Band RoFormer)
    final_norm: bool = True  # RMSNorm after the last block (BS-RoFormer)
    freqs_per_bands: tuple = DEFAULT_FREQS_PER_BANDS  # BS-RoFormer
    num_bands: int = 60  # Mel-Band RoFormer
    sample_rate: int = 44100
    n_fft: int = 2048
    hop_length: int = 441
    win_length: int = 2048
    zero_dc: bool = True
    extra: dict = field(default_factory=dict)


# ---- parts ----


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class Rotary(nn.Module):
    """Rotary position embedding over the whole head dimension (interleaved pairs, theta 10000)."""

    def __init__(self, dim: int, theta: float = 10000.0):
        super().__init__()
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
        self.register_buffer("freqs", freqs)

    def forward(self, t: torch.Tensor) -> torch.Tensor:  # [..., n, d]
        n = t.shape[-2]
        pos = torch.arange(n, device=t.device, dtype=self.freqs.dtype)
        ang = torch.einsum("n,f->nf", pos, self.freqs.to(t.device))
        ang = ang.repeat_interleave(2, dim=-1)
        x = rearrange(t, "... (d r) -> ... d r", r=2)
        x1, x2 = x.unbind(dim=-1)
        rot = rearrange(torch.stack((-x2, x1), dim=-1), "... d r -> ... (d r)")
        return t * ang.cos().to(t.dtype) + rot * ang.sin().to(t.dtype)


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int):
        super().__init__()
        inner = dim * mult
        self.net = nn.Sequential(RMSNorm(dim), nn.Linear(dim, inner), nn.GELU(), nn.Dropout(0.0), nn.Linear(inner, dim), nn.Dropout(0.0))

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, rotary: Rotary, gated: bool):
        super().__init__()
        self.heads = heads
        inner = heads * dim_head
        self.rotary_embed = rotary
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads) if gated else None
        self.to_out = nn.Sequential(nn.Linear(inner, dim, bias=False), nn.Dropout(0.0))

    def forward(self, x):
        x = self.norm(x)
        q, k, v = rearrange(self.to_qkv(x), "b n (qkv h d) -> qkv b h n d", qkv=3, h=self.heads)
        q, k = self.rotary_embed(q), self.rotary_embed(k)
        out = attention(q, k, v)
        if self.to_gates is not None:
            out = out * rearrange(self.to_gates(x), "b n h -> b h n 1").sigmoid()
        return self.to_out(rearrange(out, "b h n d -> b n (h d)"))


class Transformer(nn.Module):
    def __init__(self, cfg: Config, depth: int, rotary: Rotary):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.ModuleList([Attention(cfg.dim, cfg.heads, cfg.dim_head, rotary, cfg.gated), FeedForward(cfg.dim, cfg.ff_mult)])
            for _ in range(depth)
        )
        self.norm = RMSNorm(cfg.dim) if cfg.norm_output else nn.Identity()

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class BandSplit(nn.Module):
    def __init__(self, dim: int, dim_inputs: tuple):
        super().__init__()
        self.dim_inputs = tuple(dim_inputs)
        self.to_features = nn.ModuleList(nn.Sequential(RMSNorm(d), nn.Linear(d, dim)) for d in self.dim_inputs)

    def forward(self, x):
        parts = x.split(self.dim_inputs, dim=-1)
        return torch.stack([f(p) for p, f in zip(parts, self.to_features)], dim=-2)


def _mlp(dim_in: int, dim_out: int, hidden: int, hidden_layers: int) -> nn.Sequential:
    dims = (dim_in, *((hidden,) * hidden_layers), dim_out)
    net: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        net.append(nn.Linear(a, b))
        if i < len(dims) - 2:
            net.append(nn.Tanh())
    return nn.Sequential(*net)


class MaskEstimator(nn.Module):
    def __init__(self, dim: int, dim_inputs: tuple, hidden_layers: int, expansion: int):
        super().__init__()
        self.to_freqs = nn.ModuleList(
            nn.Sequential(_mlp(dim, d * 2, dim * expansion, hidden_layers), nn.GLU(dim=-1)) for d in dim_inputs
        )

    def forward(self, x):
        return torch.cat([mlp(f) for f, mlp in zip(x.unbind(dim=-2), self.to_freqs)], dim=-1)


# ---- mel filter bank (Slaney scale and norm, as librosa.filters.mel) ----


def _hz_to_mel(f: np.ndarray) -> np.ndarray:
    f = np.asarray(f, dtype=np.float64)
    f_sp = 200.0 / 3
    mel = f / f_sp
    min_log_hz, min_log_mel, logstep = 1000.0, 1000.0 / f_sp, math.log(6.4) / 27.0
    big = f >= min_log_hz
    mel = np.where(big, min_log_mel + np.log(np.maximum(f, 1e-12) / min_log_hz) / logstep, mel)
    return mel


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    f_sp = 200.0 / 3
    min_log_hz, min_log_mel, logstep = 1000.0, 1000.0 / f_sp, math.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


def mel_filter_bank(sr: int, n_fft: int, n_mels: int) -> torch.Tensor:
    fftfreqs = np.linspace(0, sr / 2, 1 + n_fft // 2)
    mel_f = _mel_to_hz(np.linspace(_hz_to_mel(np.array(0.0)), _hz_to_mel(np.array(sr / 2.0)), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    weights = np.zeros((n_mels, 1 + n_fft // 2), dtype=np.float32)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0, np.minimum(lower, upper))
    weights *= (2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels]))[:, None].astype(np.float32)
    return torch.from_numpy(weights)


def mel_bands(cfg: Config) -> tuple[torch.Tensor, torch.Tensor]:
    """(freqs_per_band bool [bands, freqs], freq_indices) as Mel-Band RoFormer builds them."""
    bank = mel_filter_bank(cfg.sample_rate, cfg.n_fft, cfg.num_bands)
    bank[0][0] = 1.0
    bank[-1, -1] = 1.0
    per_band = bank > 0
    if not bool(per_band.any(dim=0).all()):
        raise ValueError("every frequency must fall in some mel band")
    idx = torch.arange(per_band.shape[1]).repeat(cfg.num_bands, 1)[per_band]
    return per_band, idx


def band_dims(cfg: Config) -> tuple:
    """Input widths of every band of the band-split layer (real and imaginary parts, all channels)."""
    ch = 2 if cfg.stereo else 1
    if cfg.arch == "bs_roformer":
        return tuple(2 * f * ch for f in cfg.freqs_per_bands)
    per_band, _ = mel_bands(cfg)
    return tuple(2 * int(n) * ch for n in per_band.sum(dim=1).tolist())


# ---- the networks ----


class Roformer(nn.Module):
    """One class for both: arch switches the band layout (fixed bands, or overlapping mel bands) and the mask recombination."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.channels = 2 if cfg.stereo else 1
        time_rot, freq_rot = Rotary(cfg.dim_head), Rotary(cfg.dim_head)
        self.layers = nn.ModuleList(
            nn.ModuleList([Transformer(cfg, cfg.time_depth, time_rot), Transformer(cfg, cfg.freq_depth, freq_rot)])
            for _ in range(cfg.depth)
        )
        self.final_norm = RMSNorm(cfg.dim) if cfg.final_norm else None
        dims = band_dims(cfg)
        self.band_split = BandSplit(cfg.dim, dims)
        self.mask_estimators = nn.ModuleList([MaskEstimator(cfg.dim, dims, cfg.mask_hidden_layers, cfg.mlp_expansion)])
        self.register_buffer("window", torch.hann_window(cfg.win_length), persistent=False)
        if cfg.arch == "mel_band_roformer":
            per_band, idx = mel_bands(cfg)
            if self.channels == 2:
                idx = (idx.repeat_interleave(2) * 2 + torch.arange(2).repeat(len(idx)))
            self.register_buffer("freq_indices", idx, persistent=False)
            self.register_buffer("num_bands_per_freq", per_band.sum(dim=0), persistent=False)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """audio [batch, channels, samples] -> the separated stem, same shape."""
        cfg = self.cfg
        b, ch, length = audio.shape
        if ch != self.channels:
            raise ValueError(f"the model takes {self.channels} channel(s), got {ch}")
        window = self.window.to(audio.device)
        stft = torch.stft(rearrange(audio, "b s t -> (b s) t"), n_fft=cfg.n_fft, hop_length=cfg.hop_length, win_length=cfg.win_length,
                          window=window, return_complex=True)
        stft = rearrange(torch.view_as_real(stft), "(b s) f t c -> b (f s) t c", b=b)
        if cfg.arch == "mel_band_roformer":
            x = stft[torch.arange(b, device=audio.device)[:, None], self.freq_indices]
        else:
            x = stft
        x = self.band_split(rearrange(x, "b f t c -> b t (f c)"))
        for time_t, freq_t in self.layers:
            x = rearrange(x, "b t f d -> b f t d")
            x = time_t(rearrange(x, "b f t d -> (b f) t d"))
            x = rearrange(x, "(b f) t d -> b t f d", b=b)
            x = freq_t(rearrange(x, "b t f d -> (b t) f d"))
            x = rearrange(x, "(b t) f d -> b t f d", b=b)
        if self.final_norm is not None:
            x = self.final_norm(x)
        mask = self.mask_estimators[0](x)
        mask = torch.view_as_complex(rearrange(mask, "b t (f c) -> b f t c", c=2).contiguous())
        spec = torch.view_as_complex(stft.contiguous())
        if cfg.arch == "mel_band_roformer":
            idx = self.freq_indices[None, :, None].expand(b, -1, spec.shape[-1])
            summed = torch.zeros_like(spec).scatter_add_(1, idx, mask.to(spec.dtype))
            denom = self.num_bands_per_freq.repeat_interleave(self.channels)[:, None].clamp(min=1e-8)
            spec = spec * (summed / denom)
        else:
            spec = spec * mask
        spec = rearrange(spec, "b (f s) t -> (b s) f t", s=self.channels)
        if cfg.zero_dc:
            spec[:, 0] = 0.0
        out = torch.istft(spec, n_fft=cfg.n_fft, hop_length=cfg.hop_length, win_length=cfg.win_length, window=window, length=length)
        return rearrange(out, "(b s) t -> b s t", b=b)
