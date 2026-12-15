"""Depth Anything 3 network (single-view path), written for the published weight layout.

Backbone: a DINOv2 ViT with the Depth Anything 3 changes (a learnt camera token that replaces the class token at the
start of the alternating stage, per-head query/key LayerNorm, 2D rotary position embedding, and for the multi-view
variants the local and the global features concatenated). Head: a DPT (the mono and metric variants, with a sky
output) or a dual DPT (depth and confidence; the ray branch that predicts the camera is not built). Only the
single-image path runs here, so the global (cross-view) blocks see the same tokens as the local ones and differ from
them only through their rotary positions, as in the official code.

The module and parameter names are the checkpoint's after the leading `model.` (`backbone.pretrained.blocks.0.attn.qkv`,
`head.scratch.refinenet1.out_conv`, ...), so a state dict loads without renaming. Written for this plugin from the
published layout; no weights are bundled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention

PATCH = 14
POS_GRID = 37  # the stored position table is 37 x 37 patches (518 px)
HEAD_DIM = 64
ROPE_BASE = 100.0
UV_RATIO = 0.1

# Layers whose features feed the head, by (dual head, block count).
OUT_LAYERS = {(True, 12): (5, 7, 9, 11), (True, 24): (11, 15, 19, 23), (False, 24): (4, 11, 17, 23)}
# Keys of a checkpoint this single-image network leaves unread: the camera encoder/decoder and the ray branch.
UNUSED_PREFIXES = ("cam_enc.", "cam_dec.")
UNUSED_PARTS = ("_aux",)


@dataclass(frozen=True)
class Config:
    dim: int
    depth: int
    dual: bool  # dual DPT head (depth + confidence) and alternating local/global blocks; else DPT with a sky head
    alt_start: int  # first block with camera token, query/key norm and rotary positions; -1 = plain ViT
    out_layers: tuple[int, ...]
    features: int
    out_channels: tuple[int, ...]

    @property
    def heads(self) -> int:
        return self.dim // HEAD_DIM

    @property
    def head_in(self) -> int:
        return self.dim * 2 if self.dual else self.dim


def infer_config(shapes: dict[str, tuple[int, ...]]) -> Config:
    """The configuration of a checkpoint (keys without the leading `model.`) from its tensor shapes."""
    try:
        dim = shapes["backbone.pretrained.cls_token"][-1]
        depth = 1 + max(int(k.split(".")[3]) for k in shapes if k.startswith("backbone.pretrained.blocks."))
        features = shapes["head.scratch.layer1_rn.weight"][0]
        out_channels = tuple(shapes[f"head.projects.{i}.weight"][0] for i in range(4))
    except (KeyError, ValueError) as exc:
        raise ValueError("not a Depth Anything 3 checkpoint (backbone or head tensors are missing)") from exc
    dual = "head.scratch.output_conv1_aux.0.0.weight" in shapes
    qk = [i for i in range(depth) if f"backbone.pretrained.blocks.{i}.attn.q_norm.weight" in shapes]
    alt_start = qk[0] if dual and qk else -1
    if dual != (alt_start >= 0) or dim % HEAD_DIM:
        raise ValueError("unsupported Depth Anything 3 layout")
    layers = OUT_LAYERS.get((dual, depth))
    if layers is None:
        raise ValueError(f"unsupported Depth Anything 3 size: {depth} blocks, {'dual' if dual else 'single'} head")
    return Config(dim, depth, dual, alt_start, layers, features, out_channels)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, qk_norm: bool) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        if qk_norm:
            self.q_norm = nn.LayerNorm(dim // heads, eps=1e-6)
            self.k_norm = nn.LayerNorm(dim // heads, eps=1e-6)
        else:
            self.q_norm = self.k_norm = None

    def forward(self, x: torch.Tensor, pos: torch.Tensor | None) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if pos is not None:
            q, k = rope(q, pos), rope(k, pos)
        return self.proj(attention(q, k, v).transpose(1, 2).reshape(b, n, c))


def rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """2D rotary embedding: the first half of the channels turns with the row, the second half with the column.
    `x` is `[B, heads, N, d]`, `pos` is `[N, 2]` (row, column; the class token sits at 0)."""
    half = x.shape[-1] // 2
    inv = 1.0 / ROPE_BASE ** (torch.arange(0, half, 2, device=x.device, dtype=torch.float32) / half)
    parts = []
    for part, p in zip(x.split(half, dim=-1), pos.unbind(-1)):
        ang = p.float()[:, None] * inv[None]
        ang = torch.cat((ang, ang), dim=-1)
        cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
        a, b = part[..., : half // 2], part[..., half // 2:]
        parts.append(part * cos + torch.cat((-b, a), dim=-1) * sin)
    return torch.cat(parts, dim=-1)


class LayerScale(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Mlp(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, qk_norm: bool) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads, qk_norm)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim)
        self.ls2 = LayerScale(dim)

    def forward(self, x: torch.Tensor, pos: torch.Tensor | None) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x), pos))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, PATCH, PATCH)


class Backbone(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_embed = PatchEmbed(cfg.dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, POS_GRID * POS_GRID + 1, cfg.dim))
        if cfg.dual:
            self.camera_token = nn.Parameter(torch.zeros(1, 2, cfg.dim))
        self.blocks = nn.ModuleList(Block(cfg.dim, cfg.heads, cfg.dual and i >= cfg.alt_start) for i in range(cfg.depth))
        self.norm = nn.LayerNorm(cfg.dim, eps=1e-6)

    def embed(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        gh, gw = x.shape[-2] // PATCH, x.shape[-1] // PATCH
        t = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        pe = self.pos_embed
        patch_pe = pe[:, 1:].reshape(1, POS_GRID, POS_GRID, -1).permute(0, 3, 1, 2)
        if (gh, gw) != (POS_GRID, POS_GRID):
            patch_pe = F.interpolate(patch_pe, size=(gh, gw), mode="bicubic", align_corners=False)
        patch_pe = patch_pe.permute(0, 2, 3, 1).flatten(1, 2)
        t = torch.cat((self.cls_token.expand(t.shape[0], -1, -1), t), dim=1)
        return t + torch.cat((pe[:, :1], patch_pe), dim=1), gh, gw

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Normalised patch tokens `[B, gh*gw, C]` of every output layer (C doubles with the dual head)."""
        cfg = self.cfg
        x, gh, gw = self.embed(x)
        pos_local = pos_global = None
        if cfg.dual:
            yy, xx = torch.meshgrid(torch.arange(gh, device=x.device), torch.arange(gw, device=x.device), indexing="ij")
            grid = torch.stack((yy, xx), dim=-1).reshape(-1, 2) + 1
            zero = torch.zeros(1, 2, dtype=grid.dtype, device=x.device)
            pos_local, pos_global = torch.cat((zero, grid)), torch.cat((zero, torch.ones_like(grid)))
        outs, local = [], x
        for i, blk in enumerate(self.blocks):
            alt = cfg.dual and i >= cfg.alt_start
            if alt and i == cfg.alt_start:
                x = torch.cat((self.camera_token[:, :1].expand(x.shape[0], -1, -1), x[:, 1:]), dim=1)
            glob = alt and i % 2 == 1
            x = blk(x, (pos_global if glob else pos_local) if alt else None)
            if not glob:
                local = x
            if i in cfg.out_layers:
                outs.append(torch.cat((local, self.norm(x)), dim=-1) if cfg.dual else self.norm(x))
        return [o[:, 1:] for o in outs]


class Pretrained(nn.Module):
    """Holds the `pretrained` level of the checkpoint's key names."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.pretrained = Backbone(cfg)


def uv_embedding(width: int, height: int, aspect: float, channels: int, like: torch.Tensor) -> torch.Tensor:
    """The fixed sine/cosine embedding of a normalised image-plane grid (aspect = image width / height), `[C, h, w]`, x0.1."""
    diag = math.sqrt(aspect * aspect + 1.0)
    sx, sy = aspect / diag, 1.0 / diag
    xs = torch.linspace(-sx * (width - 1) / width, sx * (width - 1) / width, width, device=like.device, dtype=torch.float32)
    ys = torch.linspace(-sy * (height - 1) / height, sy * (height - 1) / height, height, device=like.device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    def sincos(p: torch.Tensor, dim: int) -> torch.Tensor:
        omega = 1.0 / 100.0 ** (torch.arange(dim // 2, device=like.device, dtype=torch.float32) / (dim / 2.0))
        o = p.reshape(-1, 1) * omega[None]
        return torch.cat((o.sin(), o.cos()), dim=1)

    emb = torch.cat((sincos(gx, channels // 2), sincos(gy, channels // 2)), dim=-1)
    return (emb.reshape(height, width, channels) * UV_RATIO).permute(2, 0, 1)


def add_uv(x: torch.Tensor, aspect: float) -> torch.Tensor:
    return x + uv_embedding(x.shape[-1], x.shape[-2], aspect, x.shape[1], x)[None].to(x.dtype)


class ResUnit(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(F.relu(self.conv1(F.relu(x)))) + x


class Fusion(nn.Module):
    def __init__(self, c: int, skip: bool = True) -> None:
        super().__init__()
        if skip:
            self.resConfUnit1 = ResUnit(c)
        self.resConfUnit2 = ResUnit(c)
        self.out_conv = nn.Conv2d(c, c, 1)
        self.skip = skip

    def forward(self, x: torch.Tensor, lateral: torch.Tensor | None = None, size: tuple[int, int] | None = None) -> torch.Tensor:
        if self.skip and lateral is not None:
            x = x + self.resConfUnit1(lateral)
        x = self.resConfUnit2(x)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=True) if size else F.interpolate(
            x, scale_factor=2.0, mode="bilinear", align_corners=True)
        return self.out_conv(x)


class Scratch(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        f = cfg.features
        for i, c in enumerate(cfg.out_channels, 1):
            setattr(self, f"layer{i}_rn", nn.Conv2d(c, f, 3, padding=1, bias=False))
        self.refinenet1, self.refinenet2, self.refinenet3 = Fusion(f), Fusion(f), Fusion(f)
        self.refinenet4 = Fusion(f, skip=False)
        self.output_conv1 = nn.Conv2d(f, f // 2, 3, padding=1)
        self.output_conv2 = self.final(f // 2, 2 if cfg.dual else 1)
        if not cfg.dual:
            self.sky_output_conv2 = self.final(f // 2, 1)

    @staticmethod
    def final(c: int, out: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(c, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, out, 1))


class Head(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.dual:
            self.norm = nn.LayerNorm(cfg.head_in)
        oc = cfg.out_channels
        self.projects = nn.ModuleList(nn.Conv2d(cfg.head_in, c, 1) for c in oc)
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(oc[0], oc[0], 4, stride=4), nn.ConvTranspose2d(oc[1], oc[1], 2, stride=2),
            nn.Identity(), nn.Conv2d(oc[3], oc[3], 3, stride=2, padding=1)])
        self.scratch = Scratch(cfg)

    def forward(self, feats: list[torch.Tensor], height: int, width: int) -> dict[str, torch.Tensor]:
        cfg, s = self.cfg, self.scratch
        gh, gw = height // PATCH, width // PATCH
        levels = []
        for i, f in enumerate(feats):
            if cfg.dual:
                f = self.norm(f)
            x = self.projects[i](f.transpose(1, 2).reshape(f.shape[0], -1, gh, gw))
            if cfg.dual:
                x = add_uv(x, width / height)
            levels.append(self.resize_layers[i](x))
        l1, l2, l3, l4 = (getattr(s, f"layer{i}_rn")(x) for i, x in enumerate(levels, 1))
        x = s.refinenet4(l4, size=l3.shape[-2:])
        x = s.refinenet3(x, l3, size=l2.shape[-2:])
        x = s.refinenet2(x, l2, size=l1.shape[-2:])
        x = s.output_conv1(s.refinenet1(x, l1))
        x = F.interpolate(x, size=(gh * PATCH, gw * PATCH), mode="bilinear", align_corners=True)
        if cfg.dual:
            x = add_uv(x, width / height)
        logits = s.output_conv2(x)
        out = {"depth": logits[:, 0].exp()}
        if cfg.dual:
            out["confidence"] = logits[:, 1].exp() + 1.0
        else:
            out["sky"] = F.relu(s.sky_output_conv2(x))[:, 0]
        return out


class DepthAnything3(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = Pretrained(cfg)
        self.head = Head(cfg)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """`x`: `[B, 3, H, W]` ImageNet-normalised, H and W multiples of 14 -> depth (and confidence or sky) `[B, H, W]`."""
        return self.head(self.backbone.pretrained.features(x), x.shape[-2], x.shape[-1])


def strip_prefix(keys):
    """Checkpoint keys (any mapping or iterable keyed by name) without the leading `model.`."""
    return {(k[6:] if k.startswith("model.") else k): k for k in keys}


def is_unused(key: str) -> bool:
    """Camera encoder/decoder and ray-branch tensors, which the single-image network does not build."""
    return key.startswith(UNUSED_PREFIXES) or any(p in key for p in UNUSED_PARTS)
