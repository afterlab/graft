"""The Hunyuan3D 2.1 ShapeVAE: a vecset autoencoder (3DShape2VecSet line) in the shap-e transformer layout.

Encoder: surface points (Fourier-embedded xyz plus normals and an edge flag) are cross-attended by a farthest-point
subset of themselves, then self-attention layers, `ln_post` and `pre_kl` give the mean and log-variance of the latent
tokens. Decoder: `post_kl`, self-attention layers, and the geometry decoder: Fourier-embedded query points cross-attend
to the decoded tokens and a linear head gives one field value per point (positive inside). Fused projections are split
per head as in shap-e (MIT). Written from the reports and the checkpoint layout (see SOURCE.md).
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn

from graft_3d.hunyuan3d.config import BOX, Conventions, VAEConfig
from graft_core.components.attention import attention

EPS = 1e-6


class FourierEmbedder(nn.Module):
    """`[x, sin(x f), cos(x f)]` with frequencies 2^0 .. 2^(n-1)."""

    def __init__(self, num_freqs: int, conv: Conventions):
        super().__init__()
        self.register_buffer("frequencies", 2.0 ** torch.arange(num_freqs, dtype=torch.float32), persistent=False)
        self.conv = conv

    def out_dim(self, dims: int = 3) -> int:
        return dims * (1 + 2 * self.frequencies.numel())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.frequencies.to(x.device)
        e = x.float()[..., :, None] * f if self.conv.fourier_coord_major else (x.float()[..., None, :] * f[:, None])
        e = e.flatten(-2)
        return torch.cat([x.float(), e.sin(), e.cos()], dim=-1)


class _QKNorm(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        self.q_norm = nn.LayerNorm(head_dim, eps=EPS)
        self.k_norm = nn.LayerNorm(head_dim, eps=EPS)


def _split(t: torch.Tensor, heads: int, parts: int, per_head: bool) -> list[torch.Tensor]:
    """`[B, N, parts * W]` -> parts tensors `[B, N, heads, W / heads]`."""
    b, n, _ = t.shape
    if per_head:
        return list(t.view(b, n, heads, -1).chunk(parts, dim=-1))
    return [c.reshape(b, n, heads, -1) for c in t.chunk(parts, dim=-1)]


class SelfAttention(nn.Module):
    def __init__(self, width: int, heads: int, conv: Conventions):
        super().__init__()
        self.heads, self.conv = heads, conv
        self.c_qkv = nn.Linear(width, 3 * width, bias=False)
        self.c_proj = nn.Linear(width, width)
        self.attention = _QKNorm(width // heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = _split(self.c_qkv(x), self.heads, 3, self.conv.qkv_per_head)
        q, k = self.attention.q_norm(q), self.attention.k_norm(k)
        return self.c_proj(attention(q, k, v, layout="bshd").flatten(2))


class CrossAttention(nn.Module):
    def __init__(self, width: int, heads: int, conv: Conventions, data_width: int | None = None):
        super().__init__()
        self.heads, self.conv = heads, conv
        self.c_q = nn.Linear(width, width, bias=False)
        self.c_kv = nn.Linear(data_width or width, 2 * width, bias=False)
        self.c_proj = nn.Linear(width, width)
        self.attention = _QKNorm(width // heads)

    def forward(self, x: torch.Tensor, data: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q = self.c_q(x).view(b, n, self.heads, -1)
        k, v = _split(self.c_kv(data), self.heads, 2, self.conv.qkv_per_head)
        q, k = self.attention.q_norm(q), self.attention.k_norm(k)
        return self.c_proj(attention(q, k, v, layout="bshd").flatten(2))


class MLP(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.c_fc = nn.Linear(width, hidden)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(hidden, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(self.gelu(self.c_fc(x)))


class ResBlock(nn.Module):
    def __init__(self, cfg: VAEConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.width, eps=EPS)
        self.attn = SelfAttention(cfg.width, cfg.heads, cfg.conv)
        self.ln_2 = nn.LayerNorm(cfg.width, eps=EPS)
        self.mlp = MLP(cfg.width, cfg.mlp_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    def __init__(self, cfg: VAEConfig, layers: int):
        super().__init__()
        self.resblocks = nn.ModuleList([ResBlock(cfg) for _ in range(layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.resblocks:
            x = block(x)
        return x


class CrossBlock(nn.Module):
    def __init__(self, cfg: VAEConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.width, eps=EPS)
        self.ln_2 = nn.LayerNorm(cfg.width, eps=EPS)
        self.attn = CrossAttention(cfg.width, cfg.heads, cfg.conv)
        self.ln_3 = nn.LayerNorm(cfg.width, eps=EPS)
        self.mlp = MLP(cfg.width, cfg.mlp_hidden)

    def forward(self, x: torch.Tensor, data: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), self.ln_2(data))
        return x + self.mlp(self.ln_3(x))


class Encoder(nn.Module):
    def __init__(self, cfg: VAEConfig, fourier: FourierEmbedder):
        super().__init__()
        self.fourier_embedder = fourier
        self.input_proj = nn.Linear(fourier.out_dim() + cfg.point_feats, cfg.width)
        self.cross_attn = CrossBlock(cfg)
        self.self_attn = Transformer(cfg, cfg.encoder_layers)
        self.ln_post = nn.LayerNorm(cfg.width, eps=EPS)

    def forward(self, points: torch.Tensor, feats: torch.Tensor, queries: int) -> torch.Tensor:
        idx = farthest_points(points, queries)
        data = self.input_proj(torch.cat([self.fourier_embedder(points), feats.float()], dim=-1).to(self.input_proj.weight.dtype))
        query = torch.gather(data, 1, idx[..., None].expand(-1, -1, data.shape[-1]))
        return self.ln_post(self.self_attn(self.cross_attn(query, data)))


class GeoDecoder(nn.Module):
    def __init__(self, cfg: VAEConfig, fourier: FourierEmbedder):
        super().__init__()
        self.fourier_embedder = fourier
        self.query_proj = nn.Linear(fourier.out_dim(), cfg.width)
        self.cross_attn_decoder = CrossBlock(cfg)
        self.ln_post = nn.LayerNorm(cfg.width, eps=EPS)
        self.output_proj = nn.Linear(cfg.width, 1)

    def forward(self, queries: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        x = self.query_proj(self.fourier_embedder(queries).to(self.query_proj.weight.dtype))
        x = self.cross_attn_decoder(x, latents)
        return self.output_proj(self.ln_post(x))[..., 0]


class ShapeVAE(nn.Module):
    def __init__(self, cfg: VAEConfig):
        super().__init__()
        self.cfg = cfg
        self.fourier_embedder = FourierEmbedder(cfg.num_freqs, cfg.conv)
        self.encoder = Encoder(cfg, self.fourier_embedder)
        self.pre_kl = nn.Linear(cfg.width, 2 * cfg.embed_dim)
        self.post_kl = nn.Linear(cfg.embed_dim, cfg.width)
        self.transformer = Transformer(cfg, cfg.decoder_layers)
        self.geo_decoder = GeoDecoder(cfg, self.fourier_embedder)

    def encode(self, points: torch.Tensor, feats: torch.Tensor, tokens: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """The latent `[B, tokens, embed_dim]` (VAE scale; multiply by the scale factor for the DiT): the posterior mean, or
        with a CPU `generator` a sample. The DiT knows samples only: their std is about 1, the mean's about a half."""
        moments = self.pre_kl(self.encoder(points, feats, tokens)).float()
        mean, logvar = moments.split(self.cfg.embed_dim, dim=-1)
        if generator is None:
            return mean
        noise = torch.randn(mean.shape, generator=generator).to(mean.device)
        return mean + (0.5 * logvar.clamp(-30.0, 20.0)).exp() * noise

    def tokens(self, latents: torch.Tensor) -> torch.Tensor:
        """Decoded tokens of VAE-scale latents (the keys and values every query point attends to)."""
        return self.transformer(self.post_kl(latents.to(self.post_kl.weight.dtype)))

    def query(self, tokens: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        return self.geo_decoder(points.to(tokens.dtype), tokens)


def farthest_points(points: torch.Tensor, k: int) -> torch.Tensor:
    """Indices `[B, k]` of a farthest-point subset (starting at index 0) of `points [B, N, 3]`."""
    b, n, _ = points.shape
    if k >= n:
        return torch.arange(n, device=points.device).expand(b, n)
    p = points.float()
    out = torch.zeros(b, k, dtype=torch.long, device=p.device)
    dist = torch.full((b, n), float("inf"), device=p.device)
    cur = torch.zeros(b, dtype=torch.long, device=p.device)
    rows = torch.arange(b, device=p.device)
    for i in range(k):
        out[:, i] = cur
        dist = torch.minimum(dist, (p - p[rows, cur][:, None]).pow(2).sum(-1))
        cur = dist.argmax(dim=1)
    return out


def grid_axis(resolution: int, device: torch.device | str = "cpu") -> torch.Tensor:
    return torch.linspace(-BOX, BOX, resolution + 1, device=device)


@torch.no_grad()
def decode_volume(vae: ShapeVAE, latents: torch.Tensor, resolution: int, *, chunk: int = 65536,
                  on_chunk: Callable[[int, int], None] | None = None) -> torch.Tensor:
    """Field values `[R + 1, R + 1, R + 1]` (indexed x, y, z) on the grid over [-BOX, BOX]^3 of one VAE-scale latent `[1, N, C]`."""
    device = vae.post_kl.weight.device
    tokens = vae.tokens(latents.to(device))
    axis = grid_axis(resolution, device)
    d = resolution + 1
    total = d**3
    out = torch.empty(total, dtype=torch.float32, device=device)
    chunks = (total + chunk - 1) // chunk
    for c, start in enumerate(range(0, total, chunk)):
        i = torch.arange(start, min(start + chunk, total), device=device)
        pts = torch.stack([axis[i // (d * d)], axis[(i // d) % d], axis[i % d]], dim=-1)
        out[start : start + i.numel()] = vae.query(tokens, pts[None])[0].float()
        if on_chunk is not None:
            on_chunk(c, chunks)
    return out.view(d, d, d)
