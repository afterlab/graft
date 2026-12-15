"""DFN5B CLIP ViT-H/14 (the image tower and the text tower), written to open_clip's parameter names so its checkpoint loads as is.

Only what MMAudio uses: images to a normalised embedding, text to the normalised sequence after the final layer norm (the text
projection and the pooled output are never used). Architecture from open_clip's ViT-H-14-378-quickgelu config (MIT, see
LICENSE-open-clip). The released checkpoint is a pickle; load it with load_state_dict_safe below (weights only).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention


@dataclass(frozen=True)
class ClipConfig:
    embed_dim: int = 1024
    image_size: int = 378
    patch_size: int = 14
    vision_width: int = 1280
    vision_layers: int = 32
    vision_heads: int = 16  # head_width 80
    vision_mlp: int = 5120
    context_length: int = 77
    vocab_size: int = 49408
    text_width: int = 1024
    text_heads: int = 16
    text_layers: int = 24


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class Attention(nn.MultiheadAttention):
    """nn.MultiheadAttention's parameters (in_proj_weight, in_proj_bias, out_proj) with a fused attention call."""

    def forward(self, x: torch.Tensor, causal: bool = False) -> torch.Tensor:  # type: ignore[override]
        b, n, d = x.shape
        q, k, v = F.linear(x, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
        q, k, v = (t.view(b, n, self.num_heads, d // self.num_heads).transpose(1, 2) for t in (q, k, v))
        o = attention(q, k, v, causal=causal)
        return self.out_proj(o.transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    def __init__(self, width: int, heads: int, mlp: int):
        super().__init__()
        self.ln_1 = nn.LayerNorm(width, eps=1e-5)
        self.attn = Attention(width, heads, batch_first=True)
        self.ln_2 = nn.LayerNorm(width, eps=1e-5)
        self.mlp = nn.Sequential()
        self.mlp.add_module("c_fc", nn.Linear(width, mlp))
        self.mlp.add_module("gelu", QuickGELU())
        self.mlp.add_module("c_proj", nn.Linear(mlp, width))

    def forward(self, x: torch.Tensor, causal: bool = False) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), causal)
        return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, mlp: int):
        super().__init__()
        self.resblocks = nn.ModuleList([Block(width, heads, mlp) for _ in range(layers)])

    def forward(self, x: torch.Tensor, causal: bool = False) -> torch.Tensor:
        for b in self.resblocks:
            x = b(x, causal)
        return x


class Visual(nn.Module):
    def __init__(self, c: ClipConfig):
        super().__init__()
        grid = c.image_size // c.patch_size
        self.conv1 = nn.Conv2d(3, c.vision_width, c.patch_size, c.patch_size, bias=False)
        self.class_embedding = nn.Parameter(torch.zeros(c.vision_width))
        self.positional_embedding = nn.Parameter(torch.zeros(grid * grid + 1, c.vision_width))
        self.ln_pre = nn.LayerNorm(c.vision_width, eps=1e-5)
        self.transformer = Transformer(c.vision_width, c.vision_layers, c.vision_heads, c.vision_mlp)
        self.ln_post = nn.LayerNorm(c.vision_width, eps=1e-5)
        self.proj = nn.Parameter(torch.zeros(c.vision_width, c.embed_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x).flatten(2).transpose(1, 2)  # a 384 px frame gives the same 27 x 27 patches as 378
        cls = self.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1)
        x = torch.cat([cls, x], dim=1) + self.positional_embedding.to(x.dtype)
        x = self.transformer(self.ln_pre(x))
        return self.ln_post(x[:, 0]) @ self.proj


class Clip(nn.Module):
    def __init__(self, c: ClipConfig = ClipConfig()):
        super().__init__()
        self.cfg = c
        self.visual = Visual(c)
        self.transformer = Transformer(c.text_width, c.text_layers, c.text_heads, c.text_width * 4)
        self.token_embedding = nn.Embedding(c.vocab_size, c.text_width)
        self.positional_embedding = nn.Parameter(torch.zeros(c.context_length, c.text_width))
        self.ln_final = nn.LayerNorm(c.text_width, eps=1e-5)
        self.text_projection = nn.Parameter(torch.zeros(c.text_width, c.embed_dim))
        self.logit_scale = nn.Parameter(torch.zeros([]))

    def encode_image(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        f = self.visual(x)
        return F.normalize(f, dim=-1) if normalize else f

    def encode_text(self, tokens: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """The sequence after ln_final, [N, 77, 1024] (what MMAudio patches open_clip to return), normalised per position."""
        x = self.token_embedding(tokens) + self.positional_embedding.to(self.token_embedding.weight.dtype)
        x = self.ln_final(self.transformer(x, causal=True))
        return F.normalize(x, dim=-1) if normalize else x


def load_state_dict_safe(path) -> dict[str, torch.Tensor]:
    """Read a checkpoint (a pickle or a safetensors file) without running pickled code: weights-only unpickling."""
    from pathlib import Path

    p = Path(path)
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(p))
    try:
        sd = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError:  # an old non-zip pickle cannot be mapped
        sd = torch.load(p, map_location="cpu", weights_only=True)
    return sd.get("state_dict", sd) if isinstance(sd, dict) else sd
