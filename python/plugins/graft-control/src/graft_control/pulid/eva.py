"""EVA02-CLIP vision tower (MIT, https://github.com/baaivision/EVA, `EVA-CLIP/rei/eva_clip/eva_vit_model.py`), the encoder
PuLID reads the parsed face with, in the release's key layout (`visual.*`; the text tower is not built).

Pre-norm ViT with a class token and learned positions; attention with separate q/k/v projections (q and v biases), 2-D
rotary embeddings on the patch tokens (interpolated from the 16 x 16 pretraining grid to the input grid), a LayerNorm
before the output projection (sub-LN), and a SwiGLU MLP with its own LayerNorm. `forward` returns the projected class
embedding and the hidden states entering blocks 4, 8, 12, 16 and 20 (the release's `0 < idx <= 20 and idx % 4 == 0`),
which PuLID's IDFormer reads.
The rotary tables are computed, so the file's `rope.freqs_*` buffers are not used.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention

EPS = 1e-6
PT_GRID = 16  # the rotary grid of pretraining
MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def _rotary(head_dim: int, grid: int) -> tuple[torch.Tensor, torch.Tensor]:
    dim = head_dim // 2
    freqs = 1.0 / (10000 ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
    t = torch.arange(grid) / grid * PT_GRID
    f = torch.einsum("i,f->if", t, freqs).repeat_interleave(2, dim=-1)  # [grid, dim]
    f = torch.cat([f[:, None, :].expand(grid, grid, dim), f[None, :, :].expand(grid, grid, dim)], dim=-1)
    f = f.reshape(-1, head_dim)
    return f.cos(), f.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x = x.unflatten(-1, (-1, 2))
    return torch.stack((-x[..., 1], x[..., 0]), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.q_bias, self.v_bias = nn.Parameter(torch.zeros(dim)), nn.Parameter(torch.zeros(dim))
        self.inner_attn_ln = nn.LayerNorm(dim, eps=EPS)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q = F.linear(x, self.q_proj.weight, self.q_bias).view(b, n, self.heads, -1).transpose(1, 2)
        k = F.linear(x, self.k_proj.weight).view(b, n, self.heads, -1).transpose(1, 2)
        v = F.linear(x, self.v_proj.weight, self.v_bias).view(b, n, self.heads, -1).transpose(1, 2)
        q = torch.cat((q[:, :, :1], (q[:, :, 1:] * cos + _rotate_half(q[:, :, 1:]) * sin).type_as(v)), dim=2)
        k = torch.cat((k[:, :, :1], (k[:, :, 1:] * cos + _rotate_half(k[:, :, 1:]) * sin).type_as(v)), dim=2)
        out = attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        return self.proj(self.inner_attn_ln(out))


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1, self.w2 = nn.Linear(dim, hidden), nn.Linear(dim, hidden)
        self.ffn_ln = nn.LayerNorm(hidden, eps=EPS)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(self.ffn_ln(F.silu(self.w1(x)) * self.w2(x)))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=EPS), nn.LayerNorm(dim, eps=EPS)
        self.attn = Attention(dim, heads)
        self.mlp = SwiGLU(dim, hidden)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, patch: int, dim: int):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, patch, patch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class EvaVision(nn.Module):
    def __init__(self, image_size: int = 336, patch: int = 14, width: int = 1024, layers: int = 24, heads: int = 16,
                 hidden: int = 2730, embed_dim: int = 768):
        super().__init__()
        self.image_size, grid = image_size, image_size // patch
        self.patch_embed = PatchEmbed(patch, width)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, width))
        self.pos_embed = nn.Parameter(torch.zeros(1, grid * grid + 1, width))
        self.blocks = nn.ModuleList(Block(width, heads, hidden) for _ in range(layers))
        self.norm = nn.LayerNorm(width, eps=EPS)
        self.head = nn.Linear(width, embed_dim)
        cos, sin = _rotary(width // heads, grid)
        self.register_buffer("freqs_cos", cos, persistent=False)
        self.register_buffer("freqs_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """`[B, 3, S, S]` normalised (CLIP mean/std) -> (`[B, embed_dim]`, hidden states before blocks 4, 8, 12, 16, 20)."""
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1).to(x.dtype), x), dim=1) + self.pos_embed.to(x.dtype)
        hidden = []
        for i, blk in enumerate(self.blocks):
            if 0 < i <= 20 and i % 4 == 0:
                hidden.append(x)
            x = blk(x, self.freqs_cos, self.freqs_sin)
        return self.head(self.norm(x)[:, 0]), hidden


def config_from_shapes(shapes: dict[str, tuple[int, ...]]) -> dict[str, int]:
    """Constructor arguments from the vision tower's tensor shapes (keys without `visual.`)."""
    width, _, patch, _ = shapes["patch_embed.proj.weight"]
    tokens = shapes["pos_embed"][1] - 1
    grid = int(round(tokens ** 0.5))
    if grid * grid != tokens:
        raise ValueError(f"pos_embed of {tokens} patch tokens is not a square grid")
    return {"image_size": grid * patch, "patch": patch, "width": width,
            "layers": 1 + max(int(k.split(".")[1]) for k in shapes if k.startswith("blocks.")), "heads": width // 64,
            "hidden": shapes["blocks.0.mlp.w1.weight"][0], "embed_dim": shapes["head.weight"][0]}


def is_rope_buffer(key: str) -> bool:
    return ".freqs_cos" in key or ".freqs_sin" in key or key.startswith(("rope.", "freqs_"))
