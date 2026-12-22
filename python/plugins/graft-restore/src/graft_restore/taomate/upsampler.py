"""TaoMate-RefVSR's paired 3-D latent upsampler: the 24-channel MiniMax H3 video latent, 2x, 3x or 4x larger in space.

The network is LBH-123-AI's pure-3-D latent upscaler (Comfyui_Minimax_h3_latent_Upscaler, MIT, its licence in
LICENSE-taomate.md) as TaoMate's release describes its changes: conv_in (3x3x3) to 512 channels, in-blocks at the input size
(a residual block conditioned on the scale every block, a depthwise temporal conv after every second one), a trilinear resize
to the target size, a spatial residual block (depthwise 1x3x3 and pointwise 1x1x1), the out-blocks, GroupNorm, SiLU and
conv_out back to 24 channels. The scale embedding is an MLP of `scale - 1`. Every size comes from the file's tensors.

Latent normalisation (the release's "checkpoint-specific" one, read from the weights): the network works on Graft's normalised
H3 latent normalised once more with the VAE's table, `(n - mean) / std`, and its output goes back with `y * std + mean`. The
weights say so: conv_in's per-channel weight grows with the table's std and conv_out's shrinks with it, and conv_out's bias
follows `-mean / std` (correlations 0.71, 0.93 and 0.90). On a picture encoded at 864x480 and at 1728x960 the x2 latent then
matches the large one better than a trilinear resize does (correlation 0.89 against 0.76); fed Graft's latent as it is the
output is noise (0.43). Clips longer than `CHUNK` latent frames run in overlapping temporal chunks, cross-faded (LBH's tiling:
replicate padding, `overlap` = the temporal kernel).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import nn

GROUPS = 32
EMBED = 64
CHUNK = 32  # latent frames per temporal chunk (LBH's)


def _table() -> tuple[torch.Tensor, torch.Tensor]:
    """The H3 video VAE's latent mean and std (the table LBH's node normalises with), [1, 24, 1, 1, 1]."""
    from graft_core.packs import h3

    return torch.tensor(h3.LATENTS_MEAN).view(1, -1, 1, 1, 1), torch.tensor(h3.LATENTS_STD).view(1, -1, 1, 1, 1)


@dataclass(frozen=True)
class UpsamplerConfig:
    latent: int = 24
    channels: int = 512
    in_blocks: int = 12  # residual blocks (a temporal conv follows every `temporal_every`-th, from the first)
    out_blocks: int = 12
    temporal_every: int = 2
    temporal_kernel: int = 5
    spatial_kernel: int = 3

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "UpsamplerConfig":
        return cls(**d)


def config_from(shapes: dict[str, tuple[int, ...]]) -> UpsamplerConfig:
    """The upsampler's sizes from its tensors; ValueError when the file is not this network."""
    need = ("conv_in.weight", "conv_out.weight", "embed.0.weight", "norm_out.weight", "spatial_residual.depthwise.weight",
            "spatial_residual.pointwise.weight")
    missing = [k for k in need if k not in shapes]
    if missing:
        raise ValueError(f"not a TaoMate-RefVSR latent upsampler (no {', '.join(missing)})")
    channels, latent = shapes["conv_in.weight"][:2]
    if shapes["embed.0.weight"] != (EMBED, 1):
        raise ValueError(f"the scale embedding is {shapes['embed.0.weight']}, expected ({EMBED}, 1)")

    def count(part: str) -> tuple[int, int, int]:
        res = {int(m.group(1)) for k in shapes if (m := re.match(rf"{part}\.(\d+)\.in_layers\.", k))}
        tem = sorted(int(m.group(1)) for k in shapes if (m := re.match(rf"{part}\.(\d+)\.dwconv\.weight$", k)))
        if not res:
            raise ValueError(f"no {part} residual blocks")
        if sorted(res | set(tem)) != list(range(len(res) + len(tem))):
            raise ValueError(f"the {part} are not numbered 0..n-1")
        kernel = shapes[f"{part}.{tem[0]}.dwconv.weight"][2] if tem else 1
        return len(res), len(tem), kernel

    n_in, t_in, kernel = count("in_blocks")
    n_out, t_out, _ = count("out_blocks")
    every = 0 if not t_in else -(-n_in // t_in)
    cfg = UpsamplerConfig(latent=int(latent), channels=int(channels), in_blocks=n_in, out_blocks=n_out, temporal_every=every,
                          temporal_kernel=int(kernel), spatial_kernel=int(shapes["spatial_residual.depthwise.weight"][-1]))
    if t_out != t_in or (every and -(-n_out // every) != t_out):
        raise ValueError(f"{t_in} temporal convs among {n_in} in-blocks and {t_out} among {n_out} out-blocks: not one layout")
    return cfg


class ResBlock(nn.Module):
    """GroupNorm, SiLU, conv; scale-and-shift from the embedding after a second GroupNorm; SiLU, conv; plus the input."""

    def __init__(self, channels: int):
        super().__init__()
        self.in_layers = nn.Sequential(nn.GroupNorm(GROUPS, channels), nn.SiLU(), nn.Conv3d(channels, channels, 3, padding=1))
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(EMBED, 2 * channels))
        self.out_norm = nn.GroupNorm(GROUPS, channels)
        self.out_layers = nn.Sequential(nn.SiLU(), nn.Identity(), nn.Conv3d(channels, channels, 3, padding=1))  # [1]: dropout, off

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.in_layers(x)
        scale, shift = self.emb_layers(emb).type(h.dtype)[..., None, None, None].chunk(2, dim=1)
        return x + self.out_layers(self.out_norm(h) * (1 + scale) + shift)


class TemporalConv(nn.Module):
    def __init__(self, channels: int, kernel: int):
        super().__init__()
        self.norm = nn.GroupNorm(GROUPS, channels)
        self.dwconv = nn.Conv3d(channels, channels, (kernel, 1, 1), padding=(kernel // 2, 0, 0), groups=channels)
        self.pwconv = nn.Conv3d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pwconv(self.dwconv(F.silu(self.norm(x))))


class SpatialResidual(nn.Module):
    def __init__(self, channels: int, kernel: int):
        super().__init__()
        self.depthwise = nn.Conv3d(channels, channels, (1, kernel, kernel), padding=(0, kernel // 2, kernel // 2), groups=channels)
        self.pointwise = nn.Conv3d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pointwise(self.depthwise(x))


def _blocks(cfg: UpsamplerConfig, count: int) -> nn.ModuleList:
    out = nn.ModuleList()
    for b in range(count):
        out.append(ResBlock(cfg.channels))
        if cfg.temporal_every and b % cfg.temporal_every == 0:
            out.append(TemporalConv(cfg.channels, cfg.temporal_kernel))
    return out


class LatentUpsampler(nn.Module):
    def __init__(self, cfg: UpsamplerConfig = UpsamplerConfig()):
        super().__init__()
        self.cfg = cfg
        self.conv_in = nn.Conv3d(cfg.latent, cfg.channels, 3, padding=1)
        self.embed = nn.Sequential(nn.Linear(1, EMBED), nn.SiLU(), nn.Linear(EMBED, EMBED))
        self.in_blocks = _blocks(cfg, cfg.in_blocks)
        self.spatial_residual = SpatialResidual(cfg.channels, cfg.spatial_kernel)
        self.out_blocks = _blocks(cfg, cfg.out_blocks)
        self.norm_out = nn.GroupNorm(GROUPS, cfg.channels)
        self.conv_out = nn.Conv3d(cfg.channels, cfg.latent, 3, padding=1)

    def _run(self, blocks: nn.ModuleList, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        for block in blocks:
            x = block(x, emb) if isinstance(block, ResBlock) else block(x)
        return x

    def segment(self, x: torch.Tensor, scale: float, size: tuple[int, int, int]) -> torch.Tensor:
        """One piece [B, 24, T, h, w] -> [B, 24, *size] (no temporal chunking)."""
        p = self.conv_in.weight
        x = x.to(p.device, p.dtype)
        emb = self.embed(torch.tensor([[float(scale) - 1.0]], device=p.device, dtype=p.dtype)).expand(x.shape[0], -1)
        x = self._run(self.in_blocks, self.conv_in(x), emb)
        x = F.interpolate(x, size=size, mode="trilinear", align_corners=False)
        x = self.spatial_residual(x)
        x = self._run(self.out_blocks, x, emb)
        return self.conv_out(F.silu(self.norm_out(x)))

    def forward(self, x: torch.Tensor, scale: int, *, chunk: int = CHUNK, check: Callable[[], None] | None = None) -> torch.Tensor:
        """A normalised H3 latent [B, 24, T, h, w] -> [B, 24, T, scale h, scale w] (float32, on the input's device)."""
        mean, std = (t.to(x.device) for t in _table())
        out = self._chunks((x.float() - mean) / std, scale, chunk, check)
        return out * std + mean

    def _chunks(self, x: torch.Tensor, scale: int, chunk: int, check: Callable[[], None] | None) -> torch.Tensor:
        b, c, t, h, w = x.shape
        size = (t, h * int(scale), w * int(scale))
        if t <= chunk:
            return self.segment(x, scale, size).float().to(x.device)
        overlap = self.cfg.temporal_kernel
        padded = F.pad(x, (0, 0, 0, 0, overlap, overlap), mode="replicate")
        out = torch.zeros(b, c, *size, dtype=torch.float32, device=x.device)
        weight = torch.zeros(1, 1, t, 1, 1, dtype=torch.float32, device=x.device)
        for start in range(0, t, chunk):
            end = min(t, start + chunk)
            lo_out, hi_out = max(0, start - overlap), min(t, end + overlap)  # the frames this chunk writes
            lo, hi = max(0, lo_out - overlap), min(t + 2 * overlap, hi_out + overlap)  # the padded frames it reads
            piece = self.segment(padded[:, :, lo:hi].contiguous(), scale, (hi - lo, size[1], size[2])).float().to(x.device)
            first = lo_out + overlap - lo
            piece = piece[:, :, first:first + hi_out - lo_out]
            ramp = torch.ones(hi_out - lo_out, dtype=torch.float32, device=x.device)
            if start > lo_out:
                n = start - lo_out
                ramp[:n] = torch.arange(1, n + 1, dtype=torch.float32, device=x.device) / (n + 1)
            if hi_out > end:
                n = hi_out - end
                ramp[-n:] = torch.arange(n, 0, -1, dtype=torch.float32, device=x.device) / (n + 1)
            out[:, :, lo_out:hi_out] += piece * ramp.view(1, 1, -1, 1, 1)
            weight[:, :, lo_out:hi_out] += ramp.view(1, 1, -1, 1, 1)
            if check is not None:
                check()
        return out / weight.clamp(min=1e-8)
