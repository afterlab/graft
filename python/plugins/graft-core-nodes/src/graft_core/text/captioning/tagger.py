"""WD tagger v3 (SmilingWolf, Apache-2.0): the EVA02 large tagger in plain torch, no timm and no ONNX runtime.

A `model.safetensors` of the timm layout (`eva02_large_patch14_448`, separate q / k / v projections, SwiGLU feed-forward with a
norm inside, 2-D rotary position embeddings on the patch tokens, average pooling) with `selected_tags.csv` beside it
(columns tag_id, name, category, count). Categories: 9 rating, 0 general, 4 character.
The picture is padded to a square with white, resized to 448 x 448 (bicubic), and normalised to -1..1.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch
from graft import module_device
from torch import nn
from torch.nn import functional as F

from graft_core.components.attention import attention

SIZE = 448
RATING, GENERAL, CHARACTER = 9, 0, 4


def rope_cache(grid: int, head_dim: int, temperature: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """`(sin, cos)`, each `[grid * grid, head_dim]`: axial rotary embedding of a square patch grid (frequencies of
    `head_dim // 4` bands per axis, each repeated for the two halves of a rotated pair)."""
    bands = 1.0 / temperature ** (torch.arange(0, head_dim // 4, dtype=torch.float32) / (head_dim // 4))
    axis = torch.arange(grid, dtype=torch.float32)
    pos = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).reshape(-1, 2, 1) * bands  # [n, 2, bands]
    angles = pos.reshape(grid * grid, -1).repeat_interleave(2, dim=-1)
    return angles.sin(), angles.cos()


def rotate(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    pair = torch.stack([-x[..., 1::2], x[..., ::2]], dim=-1).flatten(-2)
    return x * cos + pair * sin


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = (p(x).view(b, n, self.heads, -1).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
        sin, cos = (t.to(x.dtype) for t in rope)
        q = torch.cat([q[:, :, :1], rotate(q[:, :, 1:], sin, cos)], dim=2)  # the class token has no position
        k = torch.cat([k[:, :, :1], rotate(k[:, :, 1:], sin, cos)], dim=2)
        out = attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(b, n, d))


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1_g = nn.Linear(dim, hidden)
        self.fc1_x = nn.Linear(dim, hidden)
        self.norm = nn.LayerNorm(hidden, eps=1e-6)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.norm(F.silu(self.fc1_g(x)) * self.fc1_x(x)))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = SwiGLU(dim, hidden)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope)
        return x + self.mlp(self.norm2(x))


class Tagger(nn.Module):
    """EVA02 with a classification head: `forward([B, 3, S, S])` -> logits `[B, classes]`."""

    def __init__(self, tags: list[dict[str, Any]], *, dim: int = 1024, depth: int = 24, heads: int = 16, hidden: int = 2730,
                 patch: int = 14, size: int = SIZE, classes: int | None = None):
        super().__init__()
        self.tags = tags
        self.size, self.grid, self.heads = size, size // patch, heads
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, dim, patch, patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid * self.grid + 1, dim))
        self.blocks = nn.ModuleList(Block(dim, heads, hidden) for _ in range(depth))
        self.fc_norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, classes or len(tags))
        sin, cos = rope_cache(self.grid, dim // heads)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("rope_cos", cos, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1).to(x.dtype), x], dim=1) + self.pos_embed.to(x.dtype)
        rope = (self.rope_sin, self.rope_cos)
        for block in self.blocks:
            x = block(x, rope)
        return self.head(self.fc_norm(x[:, 1:].mean(dim=1)))

    def prepare(self, image: torch.Tensor) -> torch.Tensor:
        """`[H, W, 3]` float 0..1 -> `[1, 3, S, S]` in -1..1: white padding to a square, bicubic resize."""
        x = image[..., :3].permute(2, 0, 1).float()
        _, h, w = x.shape
        side = max(h, w)
        canvas = torch.ones(3, side, side)
        top, left = (side - h) // 2, (side - w) // 2
        canvas[:, top:top + h, left:left + w] = x
        canvas = F.interpolate(canvas.unsqueeze(0), size=(self.size, self.size), mode="bicubic", align_corners=False, antialias=True)
        return (canvas.clamp_(0, 1) - 0.5) / 0.5

    @torch.inference_mode()
    def probabilities(self, image: torch.Tensor) -> torch.Tensor:
        device = module_device(self)
        logits = self(self.prepare(image).to(device, self.head.weight.dtype))
        return torch.sigmoid(logits.float())[0].cpu()


def read_tags(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8", newline="") as f:
        return [{"name": r["name"], "category": int(r["category"])} for r in csv.DictReader(f)]


def load(path: Path, dtype: torch.dtype) -> Tagger:
    from safetensors.torch import load_file

    # beside the file, or in the folder Graft downloads it into
    own = path.parent / f"{path.stem}-tags"
    csv_path = (own if own.is_dir() else path.parent) / "selected_tags.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"selected_tags.csv is missing beside {path.name}")
    tags = read_tags(csv_path)
    state = load_file(str(path))
    try:
        head, dim = state["head.weight"].shape
        depth = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("blocks."))
        hidden = state["blocks.0.mlp.fc1_g.weight"].shape[0]
        patch = state["patch_embed.proj.weight"].shape[-1]
        side = round((state["pos_embed"].shape[1] - 1) ** 0.5) * patch
    except (KeyError, ValueError) as err:
        raise ValueError(f"{path.name} is not a timm EVA02 tagger file ({err})") from err
    if head != len(tags):
        raise ValueError(f"{path.name} has {head} outputs but selected_tags.csv has {len(tags)} tags")
    with torch.device("meta"):
        model = Tagger(tags, dim=dim, depth=depth, heads=16 if dim == 1024 else max(1, dim // 64), hidden=hidden, patch=patch, size=side)
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    extra = sorted(set(state) - set(expected))
    if missing or extra:
        raise ValueError(f"{path.name} does not fit the EVA02 tagger: {len(missing)} missing ({missing[:3]}), {len(extra)} unexpected ({extra[:3]})")
    model.load_state_dict({k: v.to(dtype) for k, v in state.items()}, assign=True)
    for name in ("rope_sin", "rope_cos"):  # non-persistent buffers: still on the meta device
        sin, cos = rope_cache(model.grid, dim // model.heads)
        setattr(model, name, sin if name == "rope_sin" else cos)
    return model.eval().requires_grad_(False)


def select(tags: list[dict[str, Any]], probs: torch.Tensor, general: float, character: float, *, underscores: bool = False,
           exclude: set[str] = frozenset()) -> dict[str, Any]:
    """Tags above their category's threshold, most likely first, and the most likely rating."""
    fix = (lambda s: s) if underscores else (lambda s: s.replace("_", " "))
    found = {GENERAL: [], CHARACTER: []}
    rating: list[tuple[str, float]] = []
    for tag, p in zip(tags, probs.tolist()):
        c, name = tag["category"], tag["name"]
        if c == RATING:
            rating.append((name, p))
        elif name in exclude or fix(name) in exclude:
            continue
        elif c == GENERAL and p >= general:
            found[GENERAL].append((fix(name), p))
        elif c == CHARACTER and p >= character:
            found[CHARACTER].append((fix(name), p))
    best = max(rating, key=lambda r: r[1])[0] if rating else ""
    # characters first, then general tags, each most likely first
    ordered = sorted(found[CHARACTER], key=lambda r: -r[1]) + sorted(found[GENERAL], key=lambda r: -r[1])
    return {"tags": [n for n, _ in ordered], "scores": [round(p, 4) for _, p in ordered], "rating": best}
