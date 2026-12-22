# Adapted from OzzyGT/flito_custom_blocks (Copyright 2026 The HuggingFace Team, Apache-2.0), gaussian_decoder_flito.py; see SOURCE.md.
"""The LiTo Gaussian decoder, and the Gaussians as a Splat.

The decoder gives `gaussians_per_voxel` Gaussians for every occupied 64^3 voxel, each within `offset_scale` of its voxel's centre:
the voxels attend to all the latent tokens, then to each other inside cubic windows (every second layer shifts the windows by half).
FLiTo's Gaussians are in the LiTo frame: z up, the input camera on the +x side looking back at the object, +y to the right of the
picture, the object inside [-1, 1]^3. The splat Graft gives turns them into OpenGL axes with the picture's camera in front: x right,
y up, z towards the camera ((x, y, z) -> (y, z, x), a rotation), with the rotations and the view-dependent colours (spherical harmonics
up to degree 3) turned with them, so the splat viewer opens on the view of the picture.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from graft_3d.flito.layers import Fourier, OutputHead, PackedSwiGLU, PerceiverAttention, window_partition, windowed_self_attention
from graft_3d.splat.rasterize import SH_C1, SH_C2, SH_C3
from graft_3d.splat.value import Splat

# LiTo (x, y, z) -> OpenGL (x right = LiTo y, y up = LiTo z, z to the camera = LiTo x).
TURN = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=torch.float64)


@dataclass(frozen=True)
class GaussianConfig:
    latent_channels: int = 32
    hidden_dim: int = 512
    num_layers: int = 6
    num_attention_heads: int = 8
    num_self_attention: int = 2
    mlp_ratio: int = 4
    num_pos_freqs: int = 32
    max_pos_freq_log2: float = 12.0
    gaussians_per_voxel: int = 64
    sh_degree: int = 3
    window_size: float = 0.25
    offset_scale: float = 0.05
    scale_max: float = 0.01
    scale_min: float = 0.001
    opacity_bias: float = 0.1

    def to_json(self) -> dict:
        return asdict(self)


class DecoderBlock(nn.Module):
    """Cross-attention from the voxel queries to the latent tokens, then windowed self-attention among the voxels."""

    def __init__(self, dim: int, latent: int, heads: int, layers: int, mlp_ratio: int, mlp_bias: bool = False):
        super().__init__()
        self.context_proj = nn.Linear(latent, latent, bias=False)
        self.cross_attn = PerceiverAttention(dim, dim, heads, context_dim=latent)
        self.cross_norm = nn.LayerNorm(dim, eps=1e-6)
        self.cross_ff = PackedSwiGLU(dim, dim * mlp_ratio, bias=mlp_bias)
        self.norms1 = nn.ModuleList([nn.LayerNorm(dim, eps=1e-6) for _ in range(layers)])
        self.attns = nn.ModuleList([PerceiverAttention(dim, dim, heads) for _ in range(layers)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(dim, eps=1e-6) for _ in range(layers)])
        self.ffs = nn.ModuleList([PackedSwiGLU(dim, dim * mlp_ratio, bias=mlp_bias) for _ in range(layers)])

    def forward(self, queries: torch.Tensor, latents: torch.Tensor, partitions) -> torch.Tensor:
        context = self.context_proj(latents)
        queries = queries + self.cross_attn(queries[None], context[None])[0]
        queries = queries + self.cross_ff(self.cross_norm(queries))
        for norm1, attn, norm2, ff, part in zip(self.norms1, self.attns, self.norms2, self.ffs, partitions):
            queries = queries + windowed_self_attention(attn, norm1(queries), part)
            queries = queries + ff(norm2(queries))
        return queries


@dataclass
class Gaussians:
    """One object's Gaussians in the LiTo frame: centres, standard deviations, unit quaternions (w, x, y, z), opacities in [0, 1] and
    spherical harmonics `[N, (degree + 1)^2, 3]`, grouped by voxel."""

    xyz: torch.Tensor
    scales: torch.Tensor
    rotations: torch.Tensor
    opacities: torch.Tensor
    sh: torch.Tensor


class GaussianDecoder(nn.Module):
    def __init__(self, cfg: GaussianConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_dim
        self.pos_embed = Fourier(cfg.num_pos_freqs, 0, cfg.max_pos_freq_log2, include_input=False)
        self.query_proj = nn.Linear(3 + self.pos_embed.out_dim, d)
        self.query_head = OutputHead(d, d)
        self.blocks = nn.ModuleList([DecoderBlock(d, cfg.latent_channels, cfg.num_attention_heads, cfg.num_self_attention, cfg.mlp_ratio)
                                     for _ in range(cfg.num_layers)])
        k, sh = cfg.gaussians_per_voxel, (cfg.sh_degree + 1) ** 2
        # Per Gaussian: offset (3), quaternion (4), scale logit (3) | opacity logit (1), SH coefficients (sh * 3).
        self.shape_head = OutputHead(d, 10 * k)
        self.color_head = OutputHead(d, (1 + sh * 3) * k)

    def forward(self, latents: torch.Tensor, voxels: torch.Tensor) -> Gaussians:
        """One object: unnormalised latent tokens `[N, C]`, occupied voxel centres `[V, 3]` in [-1, 1]."""
        cfg, k = self.cfg, self.cfg.gaussians_per_voxel
        dtype = self.query_proj.weight.dtype
        latents = latents.to(dtype)
        queries = self.query_head(self.query_proj(torch.cat([voxels, self.pos_embed(voxels)], dim=-1).to(dtype)))
        parts = [window_partition(voxels, cfg.window_size, 0.5 * (i % 2) * cfg.window_size) for i in range(cfg.num_self_attention)]
        for block in self.blocks:
            queries = block(queries, latents, parts)
        v = voxels.shape[0]
        shape = self.shape_head(queries).reshape(v, k, 10)
        color = self.color_head(queries).reshape(v, k, -1)
        offsets, quats, scale_logits = shape.split([3, 4, 3], dim=-1)
        xyz = (offsets.sigmoid() * 2 - 1) * cfg.offset_scale + voxels[:, None]
        rotations = torch.nn.functional.normalize(quats, dim=-1)
        scales = ((scale_logits.sigmoid() * cfg.scale_max) ** 2 + cfg.scale_min**2).sqrt()
        opacities = (color[..., :1] + cfg.opacity_bias).sigmoid()
        sh = color[..., 1:].reshape(v, k, (cfg.sh_degree + 1) ** 2, 3)
        return Gaussians(xyz.reshape(-1, 3), scales.reshape(-1, 3), rotations.reshape(-1, 4), opacities.reshape(-1, 1), sh.reshape(v * k, -1, 3))


def occupied_centres(occupancy: torch.Tensor) -> torch.Tensor:
    """A `[64, 64, 64]` bool grid with axes (z, y, x) -> the occupied voxels' centres `[V, 3]` (x, y, z) in [-1, 1], ordered by x,
    then y, then z."""
    ijk = torch.nonzero(occupancy.permute(2, 1, 0))
    return (ijk.float() + 0.5) * (2.0 / occupancy.shape[-1]) - 1


def sh_basis(dirs: torch.Tensor, k: int) -> torch.Tensor:
    """The first `k` higher spherical harmonics `[N, k]` of unit `dirs [N, 3]`, as the rasteriser (graft_3d.splat.rasterize.sh_colors)
    weighs the coefficients: 3DGS's order and signs."""
    x, y, z = dirs.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    cols = [-SH_C1 * y, SH_C1 * z, -SH_C1 * x,
            SH_C2[0] * x * y, SH_C2[1] * y * z, SH_C2[2] * (2 * zz - xx - yy), SH_C2[3] * x * z, SH_C2[4] * (xx - yy),
            SH_C3[0] * y * (3 * xx - yy), SH_C3[1] * x * y * z, SH_C3[2] * y * (4 * zz - xx - yy), SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy),
            SH_C3[4] * x * (4 * zz - xx - yy), SH_C3[5] * z * (xx - yy), SH_C3[6] * x * (xx - 3 * yy)]
    return torch.stack(cols[:k], dim=-1)


def sh_turn(r: torch.Tensor, k: int) -> torch.Tensor:
    """`[k, k]` M such that coefficients c seen in a frame turned by the rotation `r` (new = r @ old) are M @ c: for every direction d,
    the colour of the turned coefficients along r @ d equals the old one along d. Fitted per band (bands do not mix under a rotation)
    on directions spread over the sphere, in float64."""
    n = 256
    i = torch.arange(n, dtype=torch.float64) + 0.5
    phi, cos_t = i * math.pi * (3 - math.sqrt(5)), 1 - 2 * i / n
    sin_t = (1 - cos_t**2).sqrt()
    d = torch.stack([sin_t * torch.cos(phi), sin_t * torch.sin(phi), cos_t], dim=-1)
    old, new = sh_basis(d, k), sh_basis(d @ r.T.to(torch.float64), k)
    m = torch.zeros(k, k, dtype=torch.float64)
    for lo, hi in ((0, 3), (3, 8), (8, 15)):
        if lo >= k:
            break
        hi = min(hi, k)
        # new[:, lo:hi] @ M_band = old[:, lo:hi]  ->  turned coefficients M_band @ c reproduce the old colours.
        m[lo:hi, lo:hi] = torch.linalg.lstsq(new[:, lo:hi], old[:, lo:hi]).solution
    return m


def quat_of(r: torch.Tensor) -> torch.Tensor:
    """The unit quaternion (w, x, y, z) of a rotation matrix (one whose trace is above -1)."""
    r = r.to(torch.float64)
    w = math.sqrt(max(0.0, 1.0 + float(r.trace()))) / 2
    return torch.tensor([w, (r[2, 1] - r[1, 2]) / (4 * w), (r[0, 2] - r[2, 0]) / (4 * w), (r[1, 0] - r[0, 1]) / (4 * w)], dtype=torch.float64)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], dim=-1)


def to_splat(g: Gaussians, name: str = "flito") -> Splat:
    """The Gaussians as a Splat in OpenGL axes, the picture's camera in front (+z), y up: centres, rotations and the higher harmonics
    turned; log scales and opacity logits (eps 1e-6) as the release's PLY writes them."""
    xyz = g.xyz.detach().double().cpu()
    sh = g.sh.detach().double().cpu()
    q = quat_mul(quat_of(TURN).expand(xyz.shape[0], 4), g.rotations.detach().double().cpu())
    rest = sh[:, 1:]
    if rest.shape[1]:
        rest = torch.einsum("ij,njc->nic", sh_turn(TURN, rest.shape[1]), rest)
    return Splat(xyz @ TURN.T, g.scales.detach().double().cpu().log(), q, torch.logit(g.opacities.detach().double().cpu().reshape(-1), eps=1e-6),
                 sh[:, 0], rest, axes="opengl", up=(0.0, 1.0, 0.0), name=name)
