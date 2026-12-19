"""The Hunyuan3D 2.1 paint networks: a multi-view (2.5D) UNet for two materials and a reference UNet.

Both are SD 2.x UNets (diffusers' UNet2DConditionModel, Apache-2.0) whose transformer blocks are wrapped: the block's
original layers sit under `transformer`, and the multi-view UNet's wrapper adds three attentions, read from the checkpoint
layout and the Hunyuan3D 2.0/2.1 and MaterialMVP reports:

* `attn_multiview`: self-attention over the tokens of every view of one material (rotary 3-D positions from the
  position map, see Conventions.rope); added in parallel with the block's self-attention, from the same normalised input.
* `attn_refview`: attention from each view to the reference UNet's features of the same layer (the reference image,
  encoded once at timestep 0); in parallel as well. Both materials' values are joined before the split into heads, so each
  material's output reads heads of both projections (Conventions.ref_values).
* `attn_dino`: cross-attention to the projected DINOv2 tokens of the reference image, beside the text cross-attention
  and from the same normalised input.

The two materials (albedo, metallic-roughness) share every layer except the self-attention projections (`attn1.processor
.to_{q,k,v,out}_mr`) and the value/output projections of the reference attention (`attn_refview.processor.to_{v,out}_mr`).
Each material reads its own learned prompt embedding (`learned_text_clip_albedo`, `learned_text_clip_mr`); the reference
UNet reads `learned_text_clip_ref`.

Batch layout of the multi-view UNet: rows ordered (guidance batch b, material m, view n).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from graft_3d.hunyuan3d.paint.config import CONTEXT_DIM, DINO_TOKENS_PER_FEATURE, Conventions
from graft_core.components.attention import attention


@dataclass
class PaintState:
    """What one forward of the networks needs beyond the latents; set on the network before each call."""

    views: int = 1
    materials: int = 2
    write: bool = False  # the reference UNet records its features
    ref: dict[str, torch.Tensor] | None = None  # block name -> [B, L, C]
    dino: torch.Tensor | None = None  # [B, T, CONTEXT_DIM] projected tokens
    voxels: dict[int, torch.Tensor] = field(default_factory=dict)  # tokens per view -> [B*N, L, 3] long voxel indices
    use_ref: bool = True
    conv: Conventions = field(default_factory=Conventions)


class _Holder:
    """Shared by every block of one network (not a module, so it is not in the state dict)."""

    def __init__(self) -> None:
        self.state = PaintState()


def _split(x: torch.Tensor, heads: int) -> torch.Tensor:
    b, n, c = x.shape
    return x.view(b, n, heads, c // heads).transpose(1, 2)


def _merge(x: torch.Tensor) -> torch.Tensor:
    b, h, n, d = x.shape
    return x.transpose(1, 2).reshape(b, n, h * d)


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int) -> torch.Tensor:
    return _merge(attention(_split(q, heads), _split(k, heads), _split(v, heads)))


def rope_dims(head_dim: int) -> tuple[int, int, int]:
    """Rotated channels per axis (x, y, z): 3/8, 3/8 and 2/8 of the head (64 -> 24, 24, 16)."""
    a = head_dim // 16 * 6
    c = head_dim - 2 * a
    return a, a, c - c % 2


def rope_3d(x: torch.Tensor, voxels: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    """Rotate [G, H, S, D] queries or keys by the voxel index [G, S, 3] of each token: one channel block per axis, neighbouring
    channels (2i, 2i + 1) form a pair."""
    d = x.shape[-1]
    out, start = [], 0
    for axis, n in enumerate(rope_dims(d)):
        if n == 0:
            continue
        part = x[..., start:start + n].float()
        freqs = theta ** (-torch.arange(0, n, 2, device=x.device, dtype=torch.float32) / n)
        ang = (voxels[..., axis].float().unsqueeze(-1) * freqs).unsqueeze(1)  # [G, 1, S, n/2]
        cos, sin = ang.cos(), ang.sin()
        a, b = part[..., 0::2], part[..., 1::2]
        out.append(torch.stack([a * cos - b * sin, b * cos + a * sin], dim=-1).flatten(-2))
        start += n
    if start < d:
        out.append(x[..., start:].float())
    return torch.cat(out, dim=-1).to(x.dtype)


class Proj(nn.Module):
    """q/k/v/out projections in diffusers' naming (`to_out.0`)."""

    def __init__(self, dim: int, heads: int, context: int | None = None) -> None:
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(context or dim, dim, bias=False)
        self.to_v = nn.Linear(context or dim, dim, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim), nn.Identity()])


class MRSelf(nn.Module):
    """The metallic-roughness projections of a block's self-attention (`attn1.processor`)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.to_q_mr = nn.Linear(dim, dim, bias=False)
        self.to_k_mr = nn.Linear(dim, dim, bias=False)
        self.to_v_mr = nn.Linear(dim, dim, bias=False)
        self.to_out_mr = nn.ModuleList([nn.Linear(dim, dim), nn.Identity()])


class MRRef(nn.Module):
    """The metallic-roughness value and output projections of the reference attention (`attn_refview.processor`)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.to_v_mr = nn.Linear(dim, dim, bias=False)
        self.to_out_mr = nn.ModuleList([nn.Linear(dim, dim), nn.Identity()])


class Block(nn.Module):
    """A wrapped diffusers BasicTransformerBlock (layer-norm variant, GEGLU feed-forward)."""

    def __init__(self, transformer: nn.Module, name: str, holder: _Holder, paint: bool) -> None:
        super().__init__()
        self.transformer = transformer
        self.name = name
        self._holder = holder
        self.paint = paint
        dim = transformer.norm1.normalized_shape[0]
        self.heads = int(transformer.attn1.heads)
        if paint:
            transformer.attn1.processor = MRSelf(dim)
            self.attn_multiview = Proj(dim, self.heads)
            self.attn_refview = Proj(dim, self.heads)
            self.attn_refview.processor = MRRef(dim)
            self.attn_dino = Proj(dim, self.heads, CONTEXT_DIM)

    # -- the attentions ------------------------------------------------------------------------------------------------

    def _self(self, n1: torch.Tensor, st: PaintState) -> torch.Tensor:
        a = self.transformer.attn1
        if not self.paint or st.materials == 1:
            return a.to_out[0](_attend(a.to_q(n1), a.to_k(n1), a.to_v(n1), self.heads))
        b = n1.shape[0] // (st.materials * st.views)
        x = n1.view(b, st.materials, st.views, *n1.shape[1:])
        alb, mr = x[:, 0].flatten(0, 1), x[:, 1].flatten(0, 1)
        p = a.processor
        out_a = a.to_out[0](_attend(a.to_q(alb), a.to_k(alb), a.to_v(alb), self.heads))
        out_m = p.to_out_mr[0](_attend(p.to_q_mr(mr), p.to_k_mr(mr), p.to_v_mr(mr), self.heads))
        return torch.stack([out_a.view(b, st.views, *n1.shape[1:]), out_m.view(b, st.views, *n1.shape[1:])], 1).flatten(0, 2)

    def _multiview(self, n1: torch.Tensor, st: PaintState) -> torch.Tensor:
        m = self.attn_multiview
        rows, length, c = n1.shape
        groups = rows // st.views
        x = n1.reshape(groups, st.views * length, c)
        q, k, v = _split(m.to_q(x), self.heads), _split(m.to_k(x), self.heads), _split(m.to_v(x), self.heads)
        vox = st.voxels.get(length)
        if st.conv.rope == "3d" and vox is not None:
            b = groups // st.materials
            vox = vox.view(b, 1, st.views * length, 3).expand(b, st.materials, -1, -1).reshape(groups, st.views * length, 3)
            q, k = rope_3d(q, vox), rope_3d(k, vox)
        out = m.to_out[0](_merge(attention(q, k, v)))
        return out.view(rows, length, c)

    def _refview(self, n1: torch.Tensor, ref: torch.Tensor, st: PaintState) -> torch.Tensor:
        r = self.attn_refview
        rows, length, c = n1.shape
        b = ref.shape[0]
        x = n1.view(b, st.materials, st.views * length, c)
        p = r.processor
        q, k = _split(r.to_q(x[:, 0]), self.heads), _split(r.to_k(ref), self.heads)
        v_a, v_m = r.to_v(ref), p.to_v_mr(ref)
        if st.conv.ref_values == "joined":  # one value vector of both materials, split into heads, each head then halved
            v_a, v_m = _split(torch.cat([v_a, v_m], dim=-1), self.heads).chunk(2, dim=-1)
        else:
            v_a, v_m = _split(v_a, self.heads), _split(v_m, self.heads)
        out = [r.to_out[0](_merge(attention(q, k, v_a)))]
        if st.materials > 1:
            q_m = q if st.conv.ref_mr_query == "shared" else _split(r.to_q(x[:, 1]), self.heads)
            out.append(p.to_out_mr[0](_merge(attention(q_m, k, v_m))))
        return torch.stack(out, 1).view(rows, length, c)

    def _dino(self, n2: torch.Tensor, dino: torch.Tensor) -> torch.Tensor:
        d = self.attn_dino
        rows, length, c = n2.shape
        b = dino.shape[0]
        x = n2.reshape(b, rows // b * length, c)
        out = d.to_out[0](_attend(d.to_q(x), d.to_k(dino), d.to_v(dino), self.heads))
        return out.view(rows, length, c)

    def forward(self, hidden_states: torch.Tensor, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
                timestep=None, cross_attention_kwargs=None, class_labels=None, **_: Any) -> torch.Tensor:
        st = self._holder.state
        t = self.transformer
        x = hidden_states
        n1 = t.norm1(x)
        if st.write:
            st.ref[self.name] = (n1 if st.conv.ref_feature == "norm" else x).detach()
        out = x + self._self(n1, st)
        if self.paint:
            if st.views > 1:
                out = out + self._multiview(n1, st)
            if st.use_ref and st.ref is not None and self.name in st.ref:
                out = out + self._refview(n1, st.ref[self.name], st)
        x = out
        n2 = t.norm2(x)
        if encoder_hidden_states is not None:
            a2 = t.attn2
            x = x + a2.to_out[0](_attend(a2.to_q(n2), a2.to_k(encoder_hidden_states), a2.to_v(encoder_hidden_states), self.heads))
        if self.paint and st.use_ref and st.dino is not None:
            x = x + self._dino(n2, st.dino)
        return x + t.ff(t.norm3(x))


def _wrap(unet: nn.Module, holder: _Holder, paint: bool) -> list[str]:
    names = []
    for name, mod in list(unet.named_modules()):
        blocks = getattr(mod, "transformer_blocks", None)
        if isinstance(blocks, nn.ModuleList):
            for i, blk in enumerate(blocks):
                if not isinstance(blk, Block):
                    blocks[i] = Block(blk, f"{name}.transformer_blocks.{i}", holder, paint)
                    names.append(blocks[i].name)
    return names


def _unet(config: dict[str, Any]) -> nn.Module:
    from diffusers import UNet2DConditionModel

    unet = UNet2DConditionModel.from_config(dict(config))
    return unet


class DinoProj(nn.Module):
    """`image_proj_model_dino`: each DINOv2 feature to DINO_TOKENS_PER_FEATURE context tokens, then a layer norm."""

    def __init__(self, dino_dim: int, context: int = CONTEXT_DIM, tokens: int = DINO_TOKENS_PER_FEATURE) -> None:
        super().__init__()
        self.tokens, self.context = tokens, context
        self.proj = nn.Linear(dino_dim, context * tokens)
        self.norm = nn.LayerNorm(context)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        b, n, _ = feats.shape
        return self.norm(self.proj(feats).reshape(b, n * self.tokens, self.context))


class PaintNet(nn.Module):
    """`unet` (multi-view, two materials) and `unet_dual` (reference) under the checkpoint's prefixes."""

    def __init__(self, main: dict[str, Any], dual: dict[str, Any], dino_dim: int = 1536, text_tokens: int = 77) -> None:
        super().__init__()
        self._main, self._dual = _Holder(), _Holder()
        self.unet = _unet(main)
        self.unet_dual = _unet(dual)
        self.blocks = _wrap(self.unet, self._main, paint=True)
        _wrap(self.unet_dual, self._dual, paint=False)
        dim = CONTEXT_DIM
        for m in ("albedo", "mr", "ref"):
            self.unet.register_parameter(f"learned_text_clip_{m}", nn.Parameter(torch.zeros(text_tokens, dim)))
        self.unet.image_proj_model_dino = DinoProj(dino_dim)

    def prompt(self, material: str) -> torch.Tensor:
        return getattr(self.unet, f"learned_text_clip_{material}")

    def project_dino(self, feats: torch.Tensor) -> torch.Tensor:
        p = next(self.unet.image_proj_model_dino.parameters())
        return self.unet.image_proj_model_dino(feats.to(p.device, p.dtype))

    @torch.no_grad()
    def reference(self, latents: torch.Tensor, conv: Conventions) -> dict[str, torch.Tensor]:
        """Run the reference UNet once on [B, 4, h, w] reference latents; returns every block's features."""
        feats: dict[str, torch.Tensor] = {}
        self._dual.state = PaintState(views=1, materials=1, write=True, ref=feats, conv=conv)
        p = next(self.unet_dual.parameters())
        b = latents.shape[0]
        t = torch.full((b,), float(conv.ref_timestep), device=p.device)
        ctx = self.prompt("ref").to(p.dtype).unsqueeze(0).expand(b, -1, -1)
        try:
            self.unet_dual(latents.to(p.device, p.dtype), t, encoder_hidden_states=ctx, return_dict=False)
        finally:
            self._dual.state = PaintState()
        return feats

    @torch.no_grad()
    def forward(self, x: torch.Tensor, t: torch.Tensor, state: PaintState) -> torch.Tensor:
        """Velocity of [B*M*N, C, h, w] inputs (noisy latent and geometry latents concatenated) at timesteps [B*M*N]."""
        p = next(self.unet.parameters())
        rows = x.shape[0]
        per = state.materials * state.views
        b = rows // per
        names = ("albedo", "mr")[: state.materials]
        ctx = torch.stack([self.prompt(m) for m in names]).to(p.dtype)  # [M, 77, C]
        ctx = ctx.view(1, state.materials, 1, *ctx.shape[1:]).expand(b, -1, state.views, -1, -1).reshape(rows, *ctx.shape[1:])
        self._main.state = state
        try:
            return self.unet(x.to(p.device, p.dtype), t.to(p.device), encoder_hidden_states=ctx, return_dict=False)[0]
        finally:
            self._main.state = PaintState()
