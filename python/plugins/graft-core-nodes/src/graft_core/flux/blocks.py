"""FLUX.1 transformer through the shared call sites (seam SM17): attention goes through `components.attention.attention`
and the double- and single-block loops through `patches.run_blocks` (hook points `flux1.double` and `flux1.single`,
`<name>.block.<i>.post`). The processor and the forward are diffusers' `FluxAttnProcessor` and
`FluxTransformer2DModel.forward` (Apache-2.0) with those two replacements and nothing else, so a run with no backend and no
patch attached is bit-identical to the stock model. Backends (SPD) and patches (SMP) plug in behind the call sites.
"""

from __future__ import annotations

import types

import torch
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_flux import _get_qkv_projections

from graft_core.components.attention import attention
from graft_core.patches import PatchContext, run_blocks

DOUBLE, SINGLE = "flux1.double", "flux1.single"


class FluxAttnProcessor:
    """Diffusers' joint (double-stream) and single-stream FLUX attention with the one attention call replaced."""

    def __call__(self, attn, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor | None = None,
                 attention_mask: torch.Tensor | None = None, image_rotary_emb: torch.Tensor | None = None):
        query, key, value, encoder_query, encoder_key, encoder_value = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        query = query.unflatten(-1, (-1, attn.head_dim))
        key = key.unflatten(-1, (-1, attn.head_dim))
        value = value.unflatten(-1, (-1, attn.head_dim))
        query = attn.norm_q(query)
        key = attn.norm_k(key)
        if attn.added_kv_proj_dim is not None:
            encoder_query = attn.norm_added_q(encoder_query.unflatten(-1, (-1, attn.head_dim)))
            encoder_key = attn.norm_added_k(encoder_key.unflatten(-1, (-1, attn.head_dim)))
            encoder_value = encoder_value.unflatten(-1, (-1, attn.head_dim))
            query = torch.cat([encoder_query, query], dim=1)
            key = torch.cat([encoder_key, key], dim=1)
            value = torch.cat([encoder_value, value], dim=1)
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        hidden_states = attention(query, key, value, mask=attention_mask, layout="bshd").flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)
        if encoder_hidden_states is not None:
            encoder_hidden_states, hidden_states = hidden_states.split_with_sizes(
                [encoder_hidden_states.shape[1], hidden_states.shape[1] - encoder_hidden_states.shape[1]], dim=1)
            hidden_states = attn.to_out[0](hidden_states.contiguous())
            hidden_states = attn.to_out[1](hidden_states)
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states.contiguous())
            return hidden_states, encoder_hidden_states
        return hidden_states


def _forward(self, hidden_states, encoder_hidden_states=None, pooled_projections=None, timestep=None, img_ids=None, txt_ids=None,
             guidance=None, joint_attention_kwargs=None, controlnet_block_samples=None, controlnet_single_block_samples=None,
             return_dict: bool = True, controlnet_blocks_repeat: bool = False):
    hidden_states = self.x_embedder(hidden_states)
    timestep = timestep.to(hidden_states.dtype) * 1000
    if guidance is not None:
        guidance = guidance.to(hidden_states.dtype) * 1000
    temb = (self.time_text_embed(timestep, pooled_projections) if guidance is None
            else self.time_text_embed(timestep, guidance, pooled_projections))
    encoder_hidden_states = self.context_embedder(encoder_hidden_states)
    if txt_ids.ndim == 3:
        txt_ids = txt_ids[0]
    if img_ids.ndim == 3:
        img_ids = img_ids[0]
    image_rotary_emb = self.pos_embed(torch.cat((txt_ids, img_ids), dim=0))
    if joint_attention_kwargs is not None and "ip_adapter_image_embeds" in joint_attention_kwargs:
        ip_adapter_image_embeds = joint_attention_kwargs.pop("ip_adapter_image_embeds")
        joint_attention_kwargs.update({"ip_hidden_states": self.encoder_hid_proj(ip_adapter_image_embeds)})

    def double(block, state, i):
        enc, hid = block(hidden_states=state[1], encoder_hidden_states=state[0], temb=temb, image_rotary_emb=image_rotary_emb,
                         joint_attention_kwargs=joint_attention_kwargs)
        if controlnet_block_samples is not None:
            if controlnet_blocks_repeat:
                hid = hid + controlnet_block_samples[i % len(controlnet_block_samples)]
            else:
                interval = int(-(-len(self.transformer_blocks) // len(controlnet_block_samples)))
                hid = hid + controlnet_block_samples[i // interval]
        return enc, hid

    def single(block, state, i):
        enc, hid = block(hidden_states=state[1], encoder_hidden_states=state[0], temb=temb, image_rotary_emb=image_rotary_emb,
                         joint_attention_kwargs=joint_attention_kwargs)
        if controlnet_single_block_samples is not None:
            interval = int(-(-len(self.single_transformer_blocks) // len(controlnet_single_block_samples)))
            hid = hid + controlnet_single_block_samples[i // interval]
        return enc, hid

    ctx = PatchContext(extras={"image_tokens": img_ids.shape[0], "text_tokens": txt_ids.shape[0]})
    state = run_blocks(DOUBLE, (encoder_hidden_states, hidden_states), ctx, self.transformer_blocks, double)
    state = run_blocks(SINGLE, state, ctx, self.single_transformer_blocks, single)
    hidden_states = self.proj_out(self.norm_out(state[1], temb))
    return Transformer2DModelOutput(sample=hidden_states) if return_dict else (hidden_states,)


def route_through_call_sites(model: torch.nn.Module) -> torch.nn.Module:
    """Give a diffusers FLUX transformer the shared-call-site processor and forward (idempotent)."""
    if getattr(model, "_graft_routed", False):
        return model
    model.set_attn_processor(FluxAttnProcessor())
    model.forward = types.MethodType(_forward, model)
    model._graft_routed = True
    return model
