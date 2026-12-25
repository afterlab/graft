"""The Qwen-Image transformer through the shared call sites (seam SM17).

The module is diffusers' `QwenImageTransformer2DModel` (Apache-2.0), so the file's names are the live names
(`transformer_blocks.N.attn.add_k_proj`, `img_mlp.net.0.proj`, `img_mod.1`, ...). Two things change, nothing else:
the joint attention calls `graft_core.components.attention.attention` (`QwenAttnProcessor`, the stock
`QwenDoubleStreamAttnProcessor2_0` with the one call replaced) and the block loop runs through
`graft_core.patches.run_blocks` (hook points below), so a run with no backend and no patch attached is the stock model.

Patch points (model patches, FU): `qwen_image.pre_blocks` gets `(text, image)` after the input projections,
`qwen_image.blocks` is the block loop (`run_blocks`; `qwen_image.blocks.block.<i>.post` after block i, on
`(text, image)`), `qwen_image.post_blocks` gets the image tokens before the output norm. The patch context's
extras carry `temb`, `rotary` (image and text frequencies), `text_mask`, `img_shapes`, `image_tokens` and
`text_tokens`, enough for a patch to run its own control blocks beside the network's.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import prod
from typing import Any

import numpy as np
import torch
from diffusers.models.transformers.transformer_qwenimage import (QwenImageTransformer2DModel, apply_rotary_emb_qwen,
                                                                 compute_text_seq_len_from_mask)

from graft_core.components.attention import attention
from graft_core.families.qwen_image import config as C
from graft_core.patches import PatchContext, point, run_blocks
from graft_core.seamless import wrap

PRE, BLOCKS, POST = "qwen_image.pre_blocks", "qwen_image.blocks", "qwen_image.post_blocks"
PATCH_POINTS = (PRE, BLOCKS, POST)


@dataclass(frozen=True)
class NetConfig:
    """`QwenImageTransformer2DModel` config keys (defaults: Qwen-Image 20B / 2512)."""

    num_layers: int = 60
    attention_head_dim: int = 128
    num_attention_heads: int = 24
    joint_attention_dim: int = 3584
    in_channels: int = C.LATENT_CHANNELS * C.PATCH * C.PATCH
    out_channels: int = C.LATENT_CHANNELS
    patch_size: int = C.PATCH
    axes_dims_rope: tuple[int, int, int] = C.ROPE_AXES
    zero_cond_t: bool = False  # Edit 2511: reference images modulated at t = 0 (IB2)
    use_additional_t_cond: bool = False  # Layered (IB2)
    use_layer3d_rope: bool = False  # Layered (IB2)

    @property
    def inner(self) -> int:
        return self.num_attention_heads * self.attention_head_dim


def config_from(header: dict[str, Any], **flags: bool) -> NetConfig:
    """Sizes from a header (network names, prefix stripped; values have `.shape` or are shapes). GGUF headers give
    logical shapes, so they read the same."""

    def shape(key: str) -> tuple[int, ...]:
        value = header[key]
        return tuple(int(d) for d in getattr(value, "shape", value))

    blocks = {int(k.split(".")[1]) for k in header if k.startswith("transformer_blocks.")}
    if not blocks:
        raise ValueError("no transformer_blocks.* tensors")
    inner, cin = shape("img_in.weight")
    head = shape("transformer_blocks.0.attn.norm_q.weight")[0]
    out = shape("proj_out.weight")[0]
    if "__index_timestep_zero__" in header:  # the Edit 2511 marker some conversions carry
        flags.setdefault("zero_cond_t", True)
    if "time_text_embed.addition_t_embedding.weight" in header:  # Layered: the layer embedding and the layer 3-D RoPE
        flags.setdefault("use_additional_t_cond", True)
        flags.setdefault("use_layer3d_rope", True)
    return NetConfig(num_layers=max(blocks) + 1, attention_head_dim=head, num_attention_heads=inner // head,
                     joint_attention_dim=shape("txt_norm.weight")[0], in_channels=cin, out_channels=out // (C.PATCH * C.PATCH),
                     **flags)


class QwenAttnProcessor:
    """diffusers' `QwenDoubleStreamAttnProcessor2_0` (joint text + image attention) with the attention call replaced."""

    def __call__(self, attn, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor | None = None,
                 encoder_hidden_states_mask: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None,
                 image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if encoder_hidden_states is None:
            raise ValueError("the Qwen-Image attention needs the text stream")
        if attention_mask is not None:
            raise ValueError("the Qwen-Image attention builds its own mask from encoder_hidden_states_mask")
        mask = None
        if encoder_hidden_states_mask is not None:
            image = torch.ones(hidden_states.shape[:2], dtype=torch.bool, device=hidden_states.device)
            mask = torch.cat([encoder_hidden_states_mask, image], dim=1)[:, None, None, :]
        seq_txt = encoder_hidden_states.shape[1]
        head_dim = attn.inner_dim // attn.heads
        q, k, v = (proj(hidden_states).unflatten(-1, (-1, head_dim)) for proj in (attn.to_q, attn.to_k, attn.to_v))
        tq, tk, tv = (proj(encoder_hidden_states).unflatten(-1, (-1, head_dim)) for proj in (attn.add_q_proj, attn.add_k_proj, attn.add_v_proj))
        if attn.norm_q is not None:
            q = attn.norm_q(q)
        if attn.norm_k is not None:
            k = attn.norm_k(k)
        if attn.norm_added_q is not None:
            tq = attn.norm_added_q(tq)
        if attn.norm_added_k is not None:
            tk = attn.norm_added_k(tk)
        if image_rotary_emb is not None and len(image_rotary_emb) == 3:  # a picture that tiles (`wrapped_rope`)
            joint = wrap.attend(torch.cat([tq, q], dim=1), torch.cat([tk, k], dim=1), torch.cat([tv, v], dim=1), *image_rotary_emb, _rotate,
                                mask=mask).flatten(2, 3)
            return self._out(attn, joint, seq_txt)
        if image_rotary_emb is not None:
            img_freqs, txt_freqs = image_rotary_emb
            q = apply_rotary_emb_qwen(q, img_freqs, use_real=False)
            k = apply_rotary_emb_qwen(k, img_freqs, use_real=False)
            tq = apply_rotary_emb_qwen(tq, txt_freqs, use_real=False)
            tk = apply_rotary_emb_qwen(tk, txt_freqs, use_real=False)
        joint_q, joint_k, joint_v = torch.cat([tq, q], dim=1), torch.cat([tk, k], dim=1), torch.cat([tv, v], dim=1)
        return self._out(attn, attention(joint_q, joint_k, joint_v, mask=mask, layout="bshd").flatten(2, 3).to(joint_q.dtype), seq_txt)

    @staticmethod
    def _out(attn, joint: torch.Tensor, seq_txt: int) -> tuple[torch.Tensor, torch.Tensor]:
        txt_out, img_out = joint[:, :seq_txt], joint[:, seq_txt:]
        img_out = attn.to_out[0](img_out.contiguous())
        if len(attn.to_out) > 1:
            img_out = attn.to_out[1](img_out)
        return img_out, attn.to_add_out(txt_out.contiguous())


def _rotate(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    return apply_rotary_emb_qwen(x, freqs, use_real=False)


def picture_grids(text: int, shapes: list[tuple[int, int, int]], tile: tuple[bool, bool]) -> wrap.Grids:
    """The sequence [text | pictures] of one call; the first picture is the one being made (references and layers after it)."""
    grids, at = [], text
    for _frames, h, w in shapes:
        grids.append((at, h, w))
        at += h * w
    return wrap.Grids(total=at, text=(0, text), grids=tuple(grids), made=0, tile=tile)


def wrapped_rope(rotary: tuple[torch.Tensor, torch.Tensor], grids: wrap.Grids, layer: int, axes: tuple[int, int, int],
                 theta: float = 10000.0) -> tuple[Any, ...]:
    """The rotations of block `layer` for a picture that tiles, as `wrap.attend` takes them, over the sequence [text | pictures]."""
    img_freqs, txt_freqs = rotary
    plain = torch.cat([txt_freqs, img_freqs])
    dev = plain.device
    rates = [theta ** (-torch.arange(0, dim, 2, dtype=torch.float64, device=dev) / dim) for dim in axes[1:]]
    blocks = []
    for index, move in grids.blocks(layer, dev):
        angles = torch.cat([move.new_zeros(grids.total, axes[0] // 2), *(move[:, i:i + 1] * rate for i, rate in enumerate(rates))], dim=1)
        blocks.append((index, (plain * torch.polar(torch.ones_like(angles), angles).to(plain.dtype),)))
    return (plain,), grids.rest(dev), blocks


class QwenImageTransformer(QwenImageTransformer2DModel):
    """diffusers' Qwen-Image transformer with the attention and the block loop on the shared call sites."""

    def __init__(self, cfg: NetConfig = NetConfig()):
        values = asdict(cfg)
        values["axes_dims_rope"] = tuple(values["axes_dims_rope"])
        super().__init__(**values)
        self.net_config = cfg
        self.set_attn_processor(QwenAttnProcessor())

    def forward(self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor | None = None,
                encoder_hidden_states_mask: torch.Tensor | None = None, timestep: torch.Tensor | None = None,
                img_shapes: list | None = None, guidance: torch.Tensor | None = None, attention_kwargs: dict | None = None,
                controlnet_block_samples=None, additional_t_cond=None, return_dict: bool = False, *,
                patch_ctx: PatchContext | None = None, tile: tuple[bool, bool] | None = None, **_unused: Any):
        """diffusers' forward (same arguments; `timestep` is the flow time in [0, 1]); returns `(sample,)` unless
        `return_dict`. Extra keyword arguments the sampler's extensions pass are ignored. `tile`: the picture
        tiles along x and y (`seamless.wrap`)."""
        hidden_states = self.img_in(hidden_states)
        timestep = timestep.to(hidden_states.dtype)
        if self.zero_cond_t:
            timestep = torch.cat([timestep, timestep * 0], dim=0)
            modulate_index = torch.tensor([[0] * prod(s[0]) + [1] * sum(prod(x) for x in s[1:]) for s in img_shapes],
                                          device=timestep.device, dtype=torch.int)
        else:
            modulate_index = None
        encoder_hidden_states = self.txt_in(self.txt_norm(encoder_hidden_states))
        text_len, _, encoder_hidden_states_mask = compute_text_seq_len_from_mask(encoder_hidden_states, encoder_hidden_states_mask)
        if guidance is not None:
            guidance = guidance.to(hidden_states.dtype) * 1000
        temb = (self.time_text_embed(timestep, hidden_states, additional_t_cond) if guidance is None
                else self.time_text_embed(timestep, guidance, hidden_states, additional_t_cond))
        rotary = self.pos_embed(img_shapes, max_txt_seq_len=text_len, device=hidden_states.device)

        ctx = patch_ctx or PatchContext()
        ctx.extras.update(temb=temb, rotary=rotary, text_mask=encoder_hidden_states_mask, img_shapes=img_shapes,
                          image_tokens=hidden_states.shape[1], text_tokens=encoder_hidden_states.shape[1])
        encoder_hidden_states, hidden_states = point(PRE, (encoder_hidden_states, hidden_states), ctx)
        blocks = self.transformer_blocks
        interval = int(np.ceil(len(blocks) / len(controlnet_block_samples))) if controlnet_block_samples is not None else 0

        grids = None if tile is None else picture_grids(encoder_hidden_states.shape[1], img_shapes[0], tile)

        def run(block, state, i):
            rope = rotary if grids is None else wrapped_rope(rotary, grids, i, self.net_config.axes_dims_rope)
            enc, hid = block(hidden_states=state[1], encoder_hidden_states=state[0], encoder_hidden_states_mask=encoder_hidden_states_mask,
                             temb=temb, image_rotary_emb=rope, joint_attention_kwargs=attention_kwargs, modulate_index=modulate_index)
            if controlnet_block_samples is not None:
                hid = hid + controlnet_block_samples[i // interval]
            return enc, hid

        _, hidden_states = run_blocks(BLOCKS, (encoder_hidden_states, hidden_states), ctx, blocks, run)
        hidden_states = point(POST, hidden_states, ctx)
        if self.zero_cond_t:
            temb = temb.chunk(2, dim=0)[0]
        output = self.proj_out(self.norm_out(hidden_states, temb))
        if return_dict:
            from diffusers.models.modeling_outputs import Transformer2DModelOutput

            return Transformer2DModelOutput(sample=output)
        return (output,)


def pack(latents: torch.Tensor) -> torch.Tensor:
    """`[B, C, h, w]` -> `[B, (h/2)(w/2), 4C]` (diffusers `QwenImagePipeline._pack_latents`)."""
    b, c, h, w = latents.shape
    x = latents.view(b, c, h // C.PATCH, C.PATCH, w // C.PATCH, C.PATCH).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(b, (h // C.PATCH) * (w // C.PATCH), c * C.PATCH * C.PATCH)


def unpack(tokens: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """The inverse of `pack` for a `[B, (h/2)(w/2), 4C]` prediction."""
    b, _, d = tokens.shape
    c = d // (C.PATCH * C.PATCH)
    x = tokens.view(b, h // C.PATCH, w // C.PATCH, c, C.PATCH, C.PATCH).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(b, c, h, w)
