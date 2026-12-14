"""PuLID's ID encoder (`IDFormer`) and FLUX cross attention (`PerceiverAttentionCA`), in the release's key layout.

IDFormer (`pulid/encoders_transformer.py` of the release): the 1280-wide id vector (ArcFace embedding + normalised EVA-CLIP
embedding) is mapped to 5 id tokens; 32 learned queries plus those tokens go through 5 groups of 2 Perceiver blocks, group
`i` attending to the id tokens and the mapped EVA-CLIP hidden states `y[i]` (577 x 1024 each); the 32 queries are then
projected by `proj_out` (a bare matrix) to the output width (2048).

PerceiverAttentionCA: the FLUX image stream (3072) attends to the id tokens (2048): `to_out(attn(to_q(norm2(img)),
to_kv(norm1(id))))`, 16 heads of 128.
"""

from __future__ import annotations

import torch
from torch import nn

from graft_control.ipadapter.projection import PerceiverAttention, _feed_forward
from graft_core.components.attention import attention

ID_GROUPS = 5


def _mapping(cin: int, out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(cin, 1024), nn.LayerNorm(1024), nn.LeakyReLU(), nn.Linear(1024, 1024), nn.LayerNorm(1024),
                         nn.LeakyReLU(), nn.Linear(1024, out))


class IDFormer(nn.Module):
    def __init__(self, dim: int = 1024, depth: int = 10, heads: int = 16, num_id_token: int = 5, num_queries: int = 32,
                 output_dim: int = 2048, ff_inner: int = 4096, id_dim: int = 1280, vit_dim: int = 1024):
        super().__init__()
        if depth % ID_GROUPS:
            raise ValueError(f"IDFormer depth must be a multiple of {ID_GROUPS}, got {depth}")
        self.num_id_token, self.dim, self.num_queries, self.per_group = num_id_token, dim, num_queries, depth // ID_GROUPS
        self.latents = nn.Parameter(torch.zeros(1, num_queries, dim))
        self.proj_out = nn.Parameter(torch.zeros(dim, output_dim))
        self.layers = nn.ModuleList(nn.ModuleList([PerceiverAttention(dim, heads), _feed_forward(dim, ff_inner)]) for _ in range(depth))
        for i in range(ID_GROUPS):
            setattr(self, f"mapping_{i}", _mapping(vit_dim, dim))
        self.id_embedding_mapping = _mapping(id_dim, dim * num_id_token)

    def forward(self, x: torch.Tensor, y: list[torch.Tensor]) -> torch.Tensor:
        """`x` `[B, 1280]` id vectors, `y` the EVA-CLIP hidden states (`[B, 577, 1024]`, at least 5) -> `[B, 32, 2048]`."""
        latents = self.latents.expand(x.shape[0], -1, -1)
        x = self.id_embedding_mapping(x).reshape(x.shape[0], -1, self.dim)
        latents = torch.cat((latents, x), dim=1)
        for i in range(ID_GROUPS):
            ctx = torch.cat((x, getattr(self, f"mapping_{i}")(y[i])), dim=1)
            for attn, ff in self.layers[i * self.per_group:(i + 1) * self.per_group]:
                latents = attn(ctx, latents) + latents
                latents = ff(latents) + latents
        return latents[:, :self.num_queries] @ self.proj_out


def idformer_config(shapes: dict[str, tuple[int, ...]]) -> dict[str, int]:
    """Constructor arguments from the tensor shapes (keys without the encoder prefix)."""
    _, queries, dim = shapes["latents"]
    depth = 1 + max(int(k.split(".")[1]) for k in shapes if k.startswith("layers."))
    return {"dim": dim, "depth": depth, "heads": shapes["layers.0.0.to_q.weight"][0] // 64,
            "num_id_token": shapes["id_embedding_mapping.6.weight"][0] // dim, "num_queries": queries,
            "output_dim": shapes["proj_out"][1], "ff_inner": shapes["layers.0.1.1.weight"][0],
            "id_dim": shapes["id_embedding_mapping.0.weight"][1], "vit_dim": shapes["mapping_0.0.weight"][1]}


class PerceiverAttentionCA(nn.Module):
    def __init__(self, dim: int = 3072, kv_dim: int = 2048, heads: int = 16, dim_head: int = 128):
        super().__init__()
        self.heads = heads
        inner = heads * dim_head
        self.norm1, self.norm2 = nn.LayerNorm(kv_dim), nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_kv = nn.Linear(kv_dim, inner * 2, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)

    def forward(self, ids: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
        b, n, _ = img.shape
        q = self.to_q(self.norm2(img)).view(b, n, self.heads, -1).transpose(1, 2)
        k, v = (t.view(b, ids.shape[1], self.heads, -1).transpose(1, 2) for t in self.to_kv(self.norm1(ids)).chunk(2, dim=-1))
        return self.to_out(attention(q, k, v).transpose(1, 2).reshape(b, n, -1))


class PulidCa(nn.Module):
    """The FLUX release's cross attentions in order (`layers[i]` = `pulid_ca.<i>`), 16 heads."""

    HEADS = 16

    def __init__(self, count: int, dim: int = 3072, kv_dim: int = 2048, inner: int = 2048):
        super().__init__()
        self.numbers = list(range(count))
        self.layers = nn.ModuleList(PerceiverAttentionCA(dim, kv_dim, self.HEADS, inner // self.HEADS) for _ in range(count))
