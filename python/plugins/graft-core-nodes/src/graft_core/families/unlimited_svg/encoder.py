"""DeepEncoder of Unlimited-SVG (DeepSeek-OCR's, `deepencoder.py` of the release): SAM ViT-B with decomposed relative positions and
window attention (global at blocks 2, 5, 8, 11), its neck and two stride-2 convolutions to 1024 channels; CLIP-L/14 reading those
features as its patch embeddings; a linear projector of both (2048 -> 1280). `DeepEncoder.forward` returns the embeddings that take
the place of the prompt's picture tokens: one row of 32 per line plus the line-end embedding, then the view separator.

The sizes come from the file's tensors (and the heads from config.json), so a small network of the same layout loads too. The global
attention runs in slices of queries: the release builds the whole relative-position bias at once (6.4 GB at 2048 x 2048), the slices give
the same numbers in a fraction of the memory.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

QUERY_SLICE = 512  # global-attention queries per slice (whole rows of the picture)


@dataclass(frozen=True)
class EncoderConfig:
    sam_width: int = 768
    sam_depth: int = 12
    sam_heads: int = 12
    sam_patch: int = 16
    sam_grid: int = 64  # the position table's side (pretrained at 1024 / 16)
    sam_mlp: int = 3072
    window: int = 14
    global_blocks: tuple[int, ...] = (2, 5, 8, 11)
    neck: int = 256
    down: tuple[int, int] = (512, 1024)
    clip_width: int = 1024
    clip_depth: int = 24
    clip_heads: int = 16
    clip_mlp: int = 4096
    clip_patch: int = 14
    clip_grid: int = 16  # 224 / 14
    embed: int = 1280  # the decoder's width

    @property
    def size(self) -> int:
        """The side of the padded picture: twice SAM's pretraining size, as the release runs it (2 x 1024 = 2048)."""
        return 2 * self.sam_grid * self.sam_patch

    @property
    def side(self) -> int:
        """Embeddings per row and rows: the picture's patches after the two stride-2 convolutions (2048 / 16 / 4 = 32)."""
        return self.size // self.sam_patch // 4

    @property
    def tokens(self) -> int:
        """Picture tokens of the prompt: `side` rows of `side + 1` (the line end), then the view separator (1,057)."""
        return self.side * (self.side + 1) + 1


# ---- SAM ViT-B ----


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class PatchEmbed(nn.Module):
    def __init__(self, patch: int, width: int):
        super().__init__()
        self.proj = nn.Conv2d(3, width, kernel_size=patch, stride=patch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).permute(0, 2, 3, 1)


class MLPBlock(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.lin1 = nn.Linear(width, hidden)
        self.lin2 = nn.Linear(hidden, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(F.gelu(self.lin1(x)))


def rel_pos(q_size: int, k_size: int, table: torch.Tensor) -> torch.Tensor:
    """`get_rel_pos`: the table resized (linearly, in float32) to 2 * size - 1 rows, then picked per query and key."""
    dist = int(2 * max(q_size, k_size) - 1)
    if table.shape[0] != dist:
        resized = F.interpolate(table.float().reshape(1, table.shape[0], -1).permute(0, 2, 1), size=dist, mode="linear").to(table.dtype)
        table = resized.reshape(-1, dist).permute(1, 0)
    q = torch.arange(q_size, device=table.device)[:, None] * max(k_size / q_size, 1.0)
    k = torch.arange(k_size, device=table.device)[None, :] * max(q_size / k_size, 1.0)
    return table[((q - k) + (k_size - 1) * max(q_size / k_size, 1.0)).long()]


class Attention(nn.Module):
    def __init__(self, width: int, heads: int, table: int):
        super().__init__()
        self.heads = heads
        head = width // heads
        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)
        self.rel_pos_h = nn.Parameter(torch.zeros(table, head))
        self.rel_pos_w = nn.Parameter(torch.zeros(table, head))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, _ = x.shape
        qkv = self.qkv(x).reshape(b, h * w, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, b * self.heads, h * w, -1).unbind(0)
        rh, rw = rel_pos(h, h, self.rel_pos_h), rel_pos(w, w, self.rel_pos_w)
        q, k, v = (t.view(b, self.heads, h * w, -1) for t in (q, k, v))
        out = torch.empty_like(q)
        rows = h if b > 1 else max(1, QUERY_SLICE // w)  # windows all at once (196 queries each); the global picture in slices of rows
        for r0 in range(0, h, rows):
            r1 = min(r0 + rows, h)
            part = q[:, :, r0 * w:r1 * w]
            r_q = part.reshape(b * self.heads, r1 - r0, w, -1)
            bias_h = torch.einsum("bhwc,hkc->bhwk", r_q, rh[r0:r1]).reshape(b * self.heads, (r1 - r0) * w, h, 1)
            bias_w = torch.einsum("bhwc,wkc->bhwk", r_q, rw).reshape(b * self.heads, (r1 - r0) * w, 1, w)
            bias = (bias_h + bias_w).view(b, self.heads, (r1 - r0) * w, h * w)
            out[:, :, r0 * w:r1 * w] = F.scaled_dot_product_attention(part, k, v, attn_mask=bias)
        out = out.view(b, self.heads, h, w, -1).permute(0, 2, 3, 1, 4).reshape(b, h, w, -1)
        return self.proj(out)


def window_partition(x: torch.Tensor, size: int) -> tuple[torch.Tensor, tuple[int, int]]:
    b, h, w, c = x.shape
    ph, pw = (size - h % size) % size, (size - w % size) % size
    if ph or pw:
        x = F.pad(x, (0, 0, 0, pw, 0, ph))
    hp, wp = h + ph, w + pw
    x = x.view(b, hp // size, size, wp // size, size, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, size, size, c), (hp, wp)


def window_unpartition(windows: torch.Tensor, size: int, padded: tuple[int, int], hw: tuple[int, int]) -> torch.Tensor:
    hp, wp = padded
    h, w = hw
    b = windows.shape[0] // (hp * wp // size // size)
    x = windows.view(b, hp // size, wp // size, size, size, -1).permute(0, 1, 3, 2, 4, 5).contiguous().view(b, hp, wp, -1)
    return x[:, :h, :w, :].contiguous() if hp > h or wp > w else x


class Block(nn.Module):
    def __init__(self, cfg: EncoderConfig, window: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.sam_width, eps=1e-6)
        self.attn = Attention(cfg.sam_width, cfg.sam_heads, 2 * (window or cfg.sam_grid) - 1)
        self.norm2 = nn.LayerNorm(cfg.sam_width, eps=1e-6)
        self.mlp = MLPBlock(cfg.sam_width, cfg.sam_mlp)
        self.window = window

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        if self.window:
            h, w = x.shape[1], x.shape[2]
            x, padded = window_partition(x, self.window)
        x = self.attn(x)
        if self.window:
            x = window_unpartition(x, self.window, padded, (h, w))
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


class SAMEncoder(nn.Module):
    """`ImageEncoderViT` of the release (`sam_model`)."""

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.patch_embed = PatchEmbed(cfg.sam_patch, cfg.sam_width)
        self.pos_embed = nn.Parameter(torch.zeros(1, cfg.sam_grid, cfg.sam_grid, cfg.sam_width))
        self.blocks = nn.ModuleList(Block(cfg, 0 if i in cfg.global_blocks else cfg.window) for i in range(cfg.sam_depth))
        self.neck = nn.Sequential(nn.Conv2d(cfg.sam_width, cfg.neck, 1, bias=False), LayerNorm2d(cfg.neck),
                                  nn.Conv2d(cfg.neck, cfg.neck, 3, padding=1, bias=False), LayerNorm2d(cfg.neck))
        self.net_2 = nn.Conv2d(cfg.neck, cfg.down[0], 3, stride=2, padding=1, bias=False)
        self.net_3 = nn.Conv2d(cfg.down[0], cfg.down[1], 3, stride=2, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        pos = self.pos_embed
        if pos.shape[1] != x.shape[1]:  # `get_abs_pos_sam`: bicubic in float32
            pos = F.interpolate(pos.permute(0, 3, 1, 2).float(), size=(x.shape[1], x.shape[1]), mode="bicubic", antialias=True,
                                align_corners=False).to(pos.dtype).permute(0, 2, 3, 1)
        x = x + pos
        for block in self.blocks:
            x = block(x)
        x = self.neck(x.permute(0, 3, 1, 2))
        return self.net_3(self.net_2(x))


# ---- CLIP-L/14 ----


class CLIPEmbeddings(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.class_embedding = nn.Parameter(torch.randn(cfg.clip_width))
        self.patch_embedding = nn.Conv2d(3, cfg.clip_width, cfg.clip_patch, stride=cfg.clip_patch, bias=False)  # in the file, unused
        self.position_embedding = nn.Embedding(cfg.clip_grid * cfg.clip_grid + 1, cfg.clip_width)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        b = patches.shape[0]
        patches = patches.flatten(2).transpose(1, 2)
        x = torch.cat([self.class_embedding.expand(b, 1, -1), patches], dim=1)
        table = self.position_embedding.weight[None]
        src, tgt = int(math.sqrt(table.shape[1] - 1)), int(math.sqrt(x.shape[1]))
        if src != tgt:  # `get_abs_pos`: the grid resized bicubically in float32, the class position kept
            grid = table[0, 1:].view(1, src, src, -1).permute(0, 3, 1, 2).contiguous().float()
            grid = F.interpolate(grid, size=(tgt, tgt), mode="bicubic", antialias=True, align_corners=False).to(table.dtype)
            table = torch.cat([table[0, :1], grid.permute(0, 2, 3, 1).reshape(tgt * tgt, -1)], dim=0)[None]
        return x + table


class CLIPAttention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv_proj = nn.Linear(width, width * 3)
        self.out_proj = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = self.qkv_proj(x).view(b, n, 3, self.heads, -1).unbind(2)
        out = F.scaled_dot_product_attention(q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3))
        return self.out_proj(out.permute(0, 2, 1, 3).reshape(b, n, -1))


class CLIPMLP(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        return self.fc2(x * torch.sigmoid(1.702 * x))  # quick GELU


class CLIPLayer(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.self_attn = CLIPAttention(cfg.clip_width, cfg.clip_heads)
        self.mlp = CLIPMLP(cfg.clip_width, cfg.clip_mlp)
        self.layer_norm1 = nn.LayerNorm(cfg.clip_width, eps=1e-5)
        self.layer_norm2 = nn.LayerNorm(cfg.clip_width, eps=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.self_attn(self.layer_norm1(x))
        return h + self.mlp(self.layer_norm2(h))


class CLIPTransformer(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.layers = nn.ModuleList(CLIPLayer(cfg) for _ in range(cfg.clip_depth))


class CLIPEncoder(nn.Module):
    """`VitModel` of the release (`vision_model`): its patch embeddings are SAM's features."""

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.embeddings = CLIPEmbeddings(cfg)
        self.transformer = CLIPTransformer(cfg)
        self.pre_layrnorm = nn.LayerNorm(cfg.clip_width, eps=1e-5)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        x = self.pre_layrnorm(self.embeddings(patches))
        for layer in self.transformer.layers:
            x = layer(x)
        return x


class Projector(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.layers = nn.Linear(cfg.clip_width + cfg.down[1], cfg.embed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def features(sam: SAMEncoder, clip: CLIPEncoder, projector: Projector, newline: torch.Tensor, separator: torch.Tensor,
             pixels: torch.Tensor) -> torch.Tensor:
    """`[1, 3, S, S]` normalised pixels -> `[tokens, embed]`: the global view of the release's no-crop branch."""
    low = sam(pixels)
    high = clip(low)
    feats = projector(torch.cat((high[:, 1:], low.flatten(2).permute(0, 2, 1)), dim=-1))
    _, hw, dim = feats.shape
    side = int(hw ** 0.5)
    feats = torch.cat([feats.view(side, side, dim), newline[None, None, :].expand(side, 1, dim)], dim=1).view(-1, dim)
    return torch.cat([feats, separator[None, :]], dim=0)
