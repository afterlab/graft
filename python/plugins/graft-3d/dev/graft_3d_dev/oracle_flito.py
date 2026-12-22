"""OzzyGT/flito_custom_blocks at a5b5fa788f1ceeb31d3bcb88c27ad4e6d4e50fe9 (Apache-2.0; Copyright 2026 The HuggingFace Team), its model code cut down for the
tests of graft_3d.flito. Written by make_oracle_flito.py: do not edit by hand.
"""

import math
import json
import struct

import dataclasses
import functools
from dataclasses import dataclass
import inspect
import types
from typing import List, Optional, Tuple

import numpy as np
import PIL.Image
import PIL.ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_3d.flito.flexicubes import FlexiCubes  # the same NVIDIA FlexiCubes file as the blocks' flexicubes_flito.py


class ModelMixin(nn.Module):
    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype


class ConfigMixin:
    pass


def register_to_config(init):
    @functools.wraps(init)
    def wrapper(self, *args, **kwargs):
        init(self, *args, **kwargs)
        bound = inspect.signature(init).bind(self, *args, **kwargs)
        bound.apply_defaults()
        values = dict(bound.arguments)
        values.pop("self")
        self.config = types.SimpleNamespace(**values)
    return wrapper


class AttentionModuleMixin:
    def set_processor(self, processor) -> None:
        self.processor = processor


class AttentionMixin:
    pass


def dispatch_attention_fn(query, key, value, attn_mask=None, backend=None, parallel_config=None):
    """diffusers' native backend: scaled dot-product attention over [B, S, H, D]."""
    out = F.scaled_dot_product_attention(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attn_mask=attn_mask)
    return out.transpose(1, 2)


class TimestepEmbedding(nn.Module):
    """diffusers.models.embeddings.TimestepEmbedding (Apache-2.0), as FLiTo uses it (linear, SiLU, linear)."""

    def __init__(self, in_channels: int, time_embed_dim: int, act_fn: str = "silu"):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim)

    def forward(self, sample):
        return self.linear_2(self.act(self.linear_1(sample)))


@dataclasses.dataclass
class Transformer2DModelOutput:
    sample: torch.Tensor


class BaseOutput:
    pass


# ======== transformer_flito.py ========

# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0. See the LICENSE and NOTICE files in this repository.
#
# A from-scratch implementation of the FLiTo / LiTo mean-flow DiT (Apple, https://github.com/apple-aiml-research/ml-flito)
# written to reproduce its computations; no code is taken from that repository.





class FLiToRMSNorm(nn.Module):
    """RMSNorm that normalizes in float32, casts back to the input dtype, then applies the scale."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x.type_as(hidden_states)


class FLiToSwiGLU(nn.Module):
    def __init__(self, dim: int, inner_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, inner_dim, bias=False)
        self.up_proj = nn.Linear(dim, inner_dim, bias=False)
        self.down_proj = nn.Linear(inner_dim, dim, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class FLiToAttnProcessor:
    _attention_backend = None
    _parallel_config = None

    def __call__(self, attn: "FLiToAttention", hidden_states: torch.Tensor) -> torch.Tensor:
        # q/k are normalized over all heads together, before the head split
        query = attn.norm_q(attn.to_q(hidden_states))
        key = attn.norm_k(attn.to_k(hidden_states))
        value = attn.to_v(hidden_states)

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        hidden_states = dispatch_attention_fn(
            query, key, value, backend=self._attention_backend, parallel_config=self._parallel_config
        )
        hidden_states = hidden_states.flatten(2, 3).to(query.dtype)
        return attn.to_out[0](hidden_states)


class FLiToAttention(nn.Module, AttentionModuleMixin):
    _default_processor_cls = FLiToAttnProcessor
    _available_processors = [FLiToAttnProcessor]

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim, bias=True)
        self.to_k = nn.Linear(dim, dim, bias=True)
        self.to_v = nn.Linear(dim, dim, bias=True)
        self.norm_q = FLiToRMSNorm(dim, eps=1e-8)
        self.norm_k = FLiToRMSNorm(dim, eps=1e-8)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=True)])
        self.set_processor(self._default_processor_cls())

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.processor(self, hidden_states)


class FLiToTransformerBlock(nn.Module):
    """Pre-norm self-attention + SwiGLU block with learned per-channel residual scales (no adaLN)."""

    def __init__(self, dim: int, heads: int, ffn_inner_dim: int):
        super().__init__()
        self.norm1 = FLiToRMSNorm(dim, eps=1e-6)
        self.attn = FLiToAttention(dim, heads)
        self.norm2 = FLiToRMSNorm(dim, eps=1e-6)
        self.ff = FLiToSwiGLU(dim, ffn_inner_dim)
        self.attn_scale = nn.Parameter(torch.zeros(dim))
        self.ff_scale = nn.Parameter(torch.zeros(dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.attn_scale * self.attn(self.norm1(hidden_states))
        hidden_states = hidden_states + self.ff_scale * self.ff(self.norm2(hidden_states))
        return hidden_states


class FLiToTimeEmbedder(nn.Module):
    """Sinusoid (cos first, max period 1e4, t in [0, 1] unscaled) followed by a SiLU MLP.

    The frequencies are a stored buffer: the released weights were trained with frequencies that differ from a fresh
    CPU computation in the last bits, and the generator is sensitive enough for that to show.
    """

    def __init__(self, dim: int, frequency_dim: int = 256):
        super().__init__()
        half = frequency_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
        self.register_buffer("freqs", freqs)
        self.timestep_embedder = TimestepEmbedding(frequency_dim, dim, act_fn="silu")

    def forward(self, timestep: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        args = timestep.float()[:, None] * self.freqs.float()[None]
        freq = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.timestep_embedder(freq.to(dtype))


class FLiToTransformerModel(ModelMixin, ConfigMixin, AttentionMixin):
    """
    The FLiTo generator: predicts the mean velocity of the LiTo latent tokens over the interval [timestep,
    timestep_end], given DINOv2 image tokens.

    The sequence is [latent tokens | image tokens | time tokens], processed with full self-attention. Latent tokens get
    no positional encoding (they are an unordered set). The time tokens are the embeddings of timestep, timestep_end and
    their difference, each repeated `num_time_tokens` times, plus a learned position table.
    """

    _supports_gradient_checkpointing = True
    _no_split_modules = ["FLiToTransformerBlock"]
    _repeated_blocks = ["FLiToTransformerBlock"]
    _skip_layerwise_casting_patterns = ["time_embed", "norm"]
    # The timestep frequencies are stored trained values that no formula reproduces; half precision would round them.
    _keep_in_fp32_modules = ["freqs"]

    @register_to_config
    def __init__(
        self,
        num_latents: int = 8192,
        latent_channels: int = 32,
        cond_channels: int = 5120,
        hidden_dim: int = 1536,
        num_layers: int = 30,
        num_attention_heads: int = 24,
        ffn_inner_dim: int = 3072,
        num_time_tokens: int = 32,
        frequency_dim: int = 256,
    ):
        super().__init__()
        self.time_embed = nn.ModuleList([FLiToTimeEmbedder(hidden_dim, frequency_dim) for _ in range(3)])
        self.time_pos_embed = nn.Parameter(torch.zeros(3 * num_time_tokens, hidden_dim))
        self.latent_proj = nn.Linear(latent_channels, hidden_dim)
        self.cond_proj_in = nn.Linear(cond_channels, hidden_dim)
        self.cond_proj_out = nn.Linear(hidden_dim, hidden_dim)
        self.transformer_blocks = nn.ModuleList(
            [FLiToTransformerBlock(hidden_dim, num_attention_heads, ffn_inner_dim) for _ in range(num_layers)]
        )
        self.norm_out = FLiToRMSNorm(hidden_dim, eps=1e-6)
        self.proj_out = nn.Linear(hidden_dim, latent_channels)
        self.gradient_checkpointing = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_end: torch.Tensor,
        return_dict: bool = True,
    ):
        """
        Args:
            hidden_states: `(batch, num_latents, latent_channels)` normalized latent tokens at `timestep`.
            encoder_hidden_states: `(batch, num_image_tokens, cond_channels)` image tokens.
            timestep: `(batch,)` interval start in [0, 1] (0 is noise, 1 is data).
            timestep_end: `(batch,)` interval end in [0, 1].

        Returns:
            The mean velocity over the interval, `(batch, num_latents, latent_channels)`.
        """
        batch_size, num_latents, _ = hidden_states.shape
        dtype = self.dtype
        timestep = timestep.expand(batch_size)
        timestep_end = timestep_end.expand(batch_size)

        time_tokens = []
        for embedder, t in zip(self.time_embed, (timestep, timestep_end, timestep_end - timestep)):
            emb = embedder(t, dtype)
            time_tokens.append(emb[:, None].expand(-1, self.config.num_time_tokens, -1))
        time_tokens = torch.cat(time_tokens, dim=1) + self.time_pos_embed[None]

        cond = self.cond_proj_out(F.gelu(self.cond_proj_in(encoder_hidden_states.to(dtype)), approximate="tanh"))
        latents = self.latent_proj(hidden_states.to(dtype))

        x = torch.cat([latents, cond, time_tokens], dim=1)
        for block in self.transformer_blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                x = self._gradient_checkpointing_func(block, x)
            else:
                x = block(x)

        output = self.proj_out(self.norm_out(x[:, :num_latents]))
        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)


# ======== layers_flito.py ========

# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0. See the LICENSE and NOTICE files in this repository.
#
# Building blocks for a from-scratch implementation of the LiTo tokenizer decoders (Apple,
# https://github.com/apple-aiml-research/ml-flito), written to reproduce their computations; no code is taken from
# that repository.





class FLiToFourierEmbedding(nn.Module):
    """[x (optional), sin(x * f), cos(x * f)] with frequencies 2^linspace(min_log2, max_log2, num_freqs).

    The sines (and cosines) are laid out coordinate-major: all frequencies of the first coordinate, then the next.
    """

    def __init__(self, num_freqs: int, min_freq_log2: float, max_freq_log2: float, include_input: bool):
        super().__init__()
        self.include_input = include_input
        # Float32 on purpose and not a buffer, so casting the model to half precision leaves it alone: the highest
        # frequency is 2^12, and a rounded frequency moves the features by whole periods.
        self.freq_bands = 2.0 ** torch.linspace(min_freq_log2, max_freq_log2, steps=num_freqs, dtype=torch.float32)
        self.out_dim = (3 if include_input else 0) + 2 * 3 * num_freqs

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        angles = (pos.float().unsqueeze(-1) * self.freq_bands.to(pos.device)).flatten(-2)
        out = [torch.sin(angles), torch.cos(angles)]
        if self.include_input:
            out.insert(0, pos)
        return torch.cat(out, dim=-1)


class FLiToGELUMLP(nn.Module):
    def __init__(self, dim: int, inner_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, inner_dim)
        self.fc2 = nn.Linear(inner_dim, dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(hidden_states), approximate="tanh"))


class FLiToPackedSwiGLU(nn.Module):
    """out = proj_out(silu(a) * b) with [a, b] = proj_in(x) split in half."""

    def __init__(self, dim: int, inner_dim: int, bias: bool = False):
        super().__init__()
        self.inner_dim = inner_dim
        self.proj_in = nn.Linear(dim, 2 * inner_dim, bias=bias)
        self.proj_out = nn.Linear(inner_dim, dim, bias=bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate, up = self.proj_in(hidden_states).split(self.inner_dim, dim=-1)
        return self.proj_out(F.silu(gate) * up)


class FLiToOutputHead(nn.Module):
    """LayerNorm -> SwiGLU -> LayerNorm -> Linear."""

    def __init__(self, dim: int, out_dim: int, mlp_bias: bool = False):
        super().__init__()
        self.norm_in = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = FLiToPackedSwiGLU(dim, dim, bias=mlp_bias)
        self.norm_out = nn.LayerNorm(dim, eps=1e-6)
        self.proj_out = nn.Linear(dim, out_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj_out(self.norm_out(self.mlp(self.norm_in(hidden_states))))


class FLiToPerceiverAttnProcessor:
    _attention_backend = None
    _parallel_config = None

    def __call__(
        self,
        attn: "FLiToPerceiverAttention",
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        if attn.is_cross_attention:
            query_in = attn.norm_query_in(hidden_states)
            context = attn.norm_context_in(encoder_hidden_states)
        else:
            query_in = context = hidden_states

        query = attn.norm_q(attn.to_q(query_in)).unflatten(-1, (attn.heads, -1))
        key = attn.norm_k(attn.to_k(context)).unflatten(-1, (attn.heads, -1))
        value = attn.to_v(context).unflatten(-1, (attn.heads, -1))

        hidden_states = dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        hidden_states = hidden_states.flatten(2, 3).to(query.dtype)
        return attn.to_out[0](hidden_states)


class FLiToPerceiverAttention(nn.Module, AttentionModuleMixin):
    """Multi-head attention with q/k RMSNorm over all heads together (eps 1e-8).

    Cross-attention also LayerNorms its query and context inputs (eps 1e-5) before the projections.
    """

    _default_processor_cls = FLiToPerceiverAttnProcessor
    _available_processors = [FLiToPerceiverAttnProcessor]

    def __init__(self, query_dim: int, inner_dim: int, heads: int, context_dim: int = None):
        super().__init__()
        self.heads = heads
        self.is_cross_attention = context_dim is not None
        context_dim = context_dim if self.is_cross_attention else query_dim
        if self.is_cross_attention:
            self.norm_query_in = nn.LayerNorm(query_dim, eps=1e-5)
            self.norm_context_in = nn.LayerNorm(context_dim, eps=1e-5)
        self.to_q = nn.Linear(query_dim, inner_dim, bias=True)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=True)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=True)
        self.norm_q = FLiToRMSNorm(inner_dim, eps=1e-8)
        self.norm_k = FLiToRMSNorm(inner_dim, eps=1e-8)
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, query_dim, bias=True)])
        self.set_processor(self._default_processor_cls())

    def forward(self, hidden_states, encoder_hidden_states=None, attention_mask=None):
        return self.processor(self, hidden_states, encoder_hidden_states, attention_mask)


def window_partition(coords: torch.Tensor, cell_width: float, shift: float):
    """Group points by the cubic window of side `cell_width` they fall in, after shifting them by `shift`.

    Args:
        coords: `(num_points, 3)`.

    Returns:
        `order` (points sorted by window), `window_ids` (window of each sorted point), `position` (index of each sorted
        point inside its window), `num_windows`, `max_len` and `lengths` (points per window).
    """
    cells = torch.floor((coords + shift) / cell_width).long()
    _, window_of_point, lengths = torch.unique(cells, dim=0, return_inverse=True, return_counts=True)
    order = torch.argsort(window_of_point, stable=True)
    window_ids = window_of_point[order]
    starts = torch.cumsum(lengths, 0) - lengths
    position = torch.arange(coords.shape[0], device=coords.device) - starts[window_ids]
    return order, window_ids, position, lengths.shape[0], int(lengths.max()), lengths


def windowed_self_attention(attn: FLiToPerceiverAttention, hidden_states: torch.Tensor, partition) -> torch.Tensor:
    """Self-attention restricted to the points of each window (`partition` from `window_partition`).

    Args:
        hidden_states: `(num_points, dim)`.
    """
    order, window_ids, position, num_windows, max_len, lengths = partition
    dim = hidden_states.shape[-1]
    padded = hidden_states.new_zeros(num_windows, max_len, dim)
    padded[window_ids, position] = hidden_states[order]
    mask = torch.arange(max_len, device=hidden_states.device)[None] < lengths[:, None]
    out = attn(padded, attention_mask=mask[:, None, None, :])
    result = torch.empty_like(hidden_states)
    result[order] = out[window_ids, position]
    return result


# ======== image_adapter_flito.py ========

# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0. See the LICENSE and NOTICE files in this repository.
#
# A from-scratch implementation of FLiTo's image conditioning (Apple, https://github.com/apple-aiml-research/ml-flito)
# written to reproduce its computations; no code is taken from that repository.




IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FLiToImageAdapter(ModelMixin, ConfigMixin):
    """
    Builds FLiTo's image tokens from DINOv2 (with registers) hidden states and the RGBA image.

    Each token is [DINOv2 block outputs of `dino_layers` concatenated, then a non-affine LayerNorm | a learned linear
    patch embedding of (normalized premultiplied RGB, alpha)]. The class and register tokens get learned rows in place
    of the patch embedding.
    """

    @register_to_config
    def __init__(
        self,
        patch_size: int = 14,
        in_channels: int = 4,
        embed_dim: int = 1024,
        num_prefix_tokens: int = 5,
        dino_layers: tuple = (4, 11, 17, 23),
    ):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.prefix_tokens = nn.Parameter(torch.zeros(num_prefix_tokens, embed_dim))

    @staticmethod
    def normalize(premultiplied_rgb: torch.Tensor) -> torch.Tensor:
        mean = premultiplied_rgb.new_tensor(IMAGENET_MEAN)[None, :, None, None]
        std = premultiplied_rgb.new_tensor(IMAGENET_STD)[None, :, None, None]
        return (premultiplied_rgb - mean) / std

    def forward(self, dino_hidden_states, pixel_values: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        """
        Args:
            dino_hidden_states: the DINOv2 model's `hidden_states` tuple (embeddings first, then one per block).
            pixel_values: `(batch, 3, H, W)` premultiplied RGB, ImageNet-normalized (the DINOv2 input).
            alpha: `(batch, 1, H, W)` in [0, 1].

        Returns:
            `(batch, num_prefix_tokens + num_patches, 4 * dino_dim + embed_dim)` image tokens.
        """
        dino = torch.cat([dino_hidden_states[i + 1] for i in self.config.dino_layers], dim=-1)
        dino = F.layer_norm(dino, dino.shape[-1:])

        patches = self.patch_embed(torch.cat([pixel_values, alpha], dim=1).to(self.dtype))
        patches = patches.flatten(2).transpose(1, 2)
        prefix = self.prefix_tokens[None].expand(patches.shape[0], -1, -1)
        learned = torch.cat([prefix, patches], dim=1)
        return torch.cat([dino.to(learned.dtype), learned], dim=-1)


# ======== voxel_decoder_flito.py ========

# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0. See the LICENSE and NOTICE files in this repository.
#
# A from-scratch implementation of the LiTo tokenizer's voxel decoder (Apple,
# https://github.com/apple-aiml-research/ml-flito), written to reproduce its computations; no code is taken from that
# repository.






class FLiToPerceiverBlock(nn.Module):
    """Cross-attention from the queries to the tokens, then self-attention layers among the queries."""

    def __init__(self, dim: int, inner_dim: int, heads: int, num_self_attention: int, mlp_ratio: int):
        super().__init__()
        self.cross_attn = FLiToPerceiverAttention(dim, inner_dim, heads, context_dim=dim)
        self.cross_norm = nn.LayerNorm(dim, eps=1e-6)
        self.cross_ff = FLiToGELUMLP(dim, dim * mlp_ratio)
        self.norms1 = nn.ModuleList([nn.LayerNorm(dim, eps=1e-6) for _ in range(num_self_attention)])
        self.attns = nn.ModuleList([FLiToPerceiverAttention(dim, inner_dim, heads) for _ in range(num_self_attention)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(dim, eps=1e-6) for _ in range(num_self_attention)])
        self.ffs = nn.ModuleList([FLiToGELUMLP(dim, dim * mlp_ratio) for _ in range(num_self_attention)])

    def forward(self, queries: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        queries = queries + self.cross_attn(queries, tokens)
        queries = queries + self.cross_ff(self.cross_norm(queries))
        for norm1, attn, norm2, ff in zip(self.norms1, self.attns, self.norms2, self.ffs):
            queries = queries + attn(norm1(queries))
            queries = queries + ff(norm2(queries))
        return queries


class FLiToVoxelDecoder(ModelMixin, ConfigMixin):
    """
    Decodes LiTo latent tokens into the 16^3 sparse-structure latent that TRELLIS's sparse-structure VAE decoder turns
    into a 64^3 occupancy grid. A learned 16^3 grid of queries (plus a Fourier embedding of the cell centers) reads the
    tokens through a perceiver.
    """

    _no_split_modules = ["FLiToPerceiverBlock"]

    @register_to_config
    def __init__(
        self,
        latent_channels: int = 32,
        hidden_dim: int = 512,
        inner_dim: int = 1024,
        num_layers: int = 4,
        num_attention_heads: int = 8,
        num_self_attention: int = 2,
        mlp_ratio: int = 4,
        resolution: int = 16,
        out_channels: int = 8,
    ):
        super().__init__()
        self.proj_in = nn.Linear(latent_channels, hidden_dim)
        self.query_embed = nn.Parameter(torch.zeros(resolution, resolution, resolution, hidden_dim))
        self.pos_embed = FLiToFourierEmbedding(
            num_freqs=hidden_dim // 4, min_freq_log2=0, max_freq_log2=math.log2(resolution) + 1, include_input=True
        )
        self.pos_proj = nn.Linear(self.pos_embed.out_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                FLiToPerceiverBlock(hidden_dim, inner_dim, num_attention_heads, num_self_attention, mlp_ratio)
                for _ in range(num_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.proj_out = nn.Linear(hidden_dim, out_channels)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """
        Args:
            latents: `(batch, num_latents, latent_channels)` unnormalized LiTo latent tokens.

        Returns:
            `(batch, out_channels, resolution, resolution, resolution)` sparse-structure latent, axes (z, y, x).
        """
        batch_size = latents.shape[0]
        res = self.config.resolution
        dim = self.config.hidden_dim
        tokens = self.proj_in(latents)

        centers = (torch.arange(res, device=latents.device, dtype=torch.float32) + 0.5) * (2.0 / res) - 1
        grid = torch.stack(torch.meshgrid(centers, centers, centers, indexing="ij"), dim=-1)
        queries = self.query_embed + self.pos_proj(self.pos_embed(grid).to(self.dtype))
        queries = queries.reshape(1, res**3, dim).expand(batch_size, -1, -1)

        for block in self.blocks:
            queries = block(queries, tokens)

        out = self.proj_out(self.norm_out(queries))
        return out.reshape(batch_size, res, res, res, -1).permute(0, 4, 1, 2, 3)


# ======== occupancy_decoder_flito.py ========

# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0. See the LICENSE and NOTICE files in this repository.
#
# A from-scratch implementation of the sparse-structure VAE decoder of TRELLIS (Microsoft,
# https://github.com/microsoft/TRELLIS, MIT), written to reproduce its computations for the weights of
# microsoft/TRELLIS-image-large (ckpts/ss_dec_conv3d_16l8_fp16).




class FLiToChannelLayerNorm3d(nn.LayerNorm):
    """LayerNorm over the channel axis of a (B, C, D, H, W) tensor, computed in float32."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.layer_norm(
            x.permute(0, 2, 3, 4, 1).float(),
            self.normalized_shape,
            self.weight.float(),
            self.bias.float(),
            self.eps,
        )
        return out.to(x.dtype).permute(0, 4, 1, 2, 3)


class FLiToResBlock3d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm1 = FLiToChannelLayerNorm3d(channels, eps=1e-5)
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm2 = FLiToChannelLayerNorm3d(channels, eps=1e-5)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + x


class FLiToUpsample3d(nn.Module):
    """Conv3d to 8x the channels, then a 2x 3D pixel shuffle."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels * 8, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        b, c, d, h, w = x.shape
        x = x.reshape(b, c // 8, 2, 2, 2, d, h, w).permute(0, 1, 5, 2, 6, 3, 7, 4)
        return x.reshape(b, c // 8, d * 2, h * 2, w * 2)


class FLiToOccupancyDecoder(ModelMixin, ConfigMixin):
    """
    Decodes a 16^3 sparse-structure latent into 64^3 occupancy logits (a cell is occupied where sigmoid(logit) >= 0.5).
    """

    _no_split_modules = ["FLiToResBlock3d"]

    @register_to_config
    def __init__(
        self,
        latent_channels: int = 8,
        out_channels: int = 1,
        block_out_channels: tuple = (512, 128, 32),
        layers_per_block: int = 2,
        num_mid_blocks: int = 2,
    ):
        super().__init__()
        self.conv_in = nn.Conv3d(latent_channels, block_out_channels[0], 3, padding=1)
        self.mid_blocks = nn.ModuleList([FLiToResBlock3d(block_out_channels[0]) for _ in range(num_mid_blocks)])
        blocks = []
        for i, channels in enumerate(block_out_channels):
            blocks.extend(FLiToResBlock3d(channels) for _ in range(layers_per_block))
            if i < len(block_out_channels) - 1:
                blocks.append(FLiToUpsample3d(channels, block_out_channels[i + 1]))
        self.blocks = nn.ModuleList(blocks)
        self.norm_out = FLiToChannelLayerNorm3d(block_out_channels[-1], eps=1e-5)
        self.conv_out = nn.Conv3d(block_out_channels[-1], out_channels, 3, padding=1)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """
        Args:
            latents: `(batch, latent_channels, 16, 16, 16)`.

        Returns:
            `(batch, out_channels, 64, 64, 64)` logits, in the axis order of the input.
        """
        h = self.conv_in(latents.to(self.dtype))
        for block in self.mid_blocks:
            h = block(h)
        for block in self.blocks:
            h = block(h)
        return self.conv_out(F.silu(self.norm_out(h)))


# ======== gaussian_decoder_flito.py ========

# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0. See the LICENSE and NOTICE files in this repository.
#
# A from-scratch implementation of the LiTo tokenizer's Gaussian decoder (Apple,
# https://github.com/apple-aiml-research/ml-flito), written to reproduce its computations; no code is taken from that
# repository.






@dataclass
class FLiToGaussians(BaseOutput):
    """
    3D Gaussians of one object, in the LiTo frame: z up, the input camera on the +x side, +y to the right of the
    input image, object inside [-1, 1]^3.

    Args:
        xyz: `(num_gaussians, 3)` centers.
        scales: `(num_gaussians, 3)` standard deviations (after activation).
        rotations: `(num_gaussians, 4)` unit quaternions, real part first (w, x, y, z).
        opacities: `(num_gaussians, 1)` in [0, 1].
        sh: `(num_gaussians, (sh_degree + 1) ** 2, 3)` spherical-harmonic color coefficients.
    """

    xyz: torch.Tensor
    scales: torch.Tensor
    rotations: torch.Tensor
    opacities: torch.Tensor
    sh: torch.Tensor

    def save_ply(self, path: str):
        """
        Write the Gaussians as a binary PLY in the layout of the original 3D Gaussian Splatting code, which most viewers
        and converters read: position, (unused) normal, SH DC and rest coefficients (channel-major), opacity as a
        logit, log scales and the quaternion (w, x, y, z). Every property is float32.
        """
        n = self.xyz.shape[0]
        sh = self.sh.detach().float().cpu()
        columns = [
            self.xyz.detach().float().cpu(),
            torch.zeros(n, 3),
            sh[:, :1].permute(0, 2, 1).reshape(n, -1),
            sh[:, 1:].permute(0, 2, 1).reshape(n, -1),
            torch.logit(self.opacities.detach().float().cpu(), eps=1e-6),
            self.scales.detach().float().cpu().log(),
            self.rotations.detach().float().cpu(),
        ]
        names = (
            ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
            + [f"f_rest_{i}" for i in range(3 * (sh.shape[1] - 1))]
            + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        )
        values = torch.cat(columns, dim=1).numpy().astype("<f4")
        header = f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
        header += "".join(f"property float {name}\n" for name in names) + "end_header\n"
        with open(path, "wb") as f:
            f.write(header.encode("ascii"))
            f.write(values.tobytes())


class FLiToGaussianDecoderBlock(nn.Module):
    """Cross-attention from the voxel queries to the latent tokens, then windowed self-attention among the voxels."""

    def __init__(
        self,
        dim: int,
        latent_channels: int,
        heads: int,
        num_self_attention: int,
        mlp_ratio: int,
        mlp_bias: bool = False,
    ):
        super().__init__()
        self.context_proj = nn.Linear(latent_channels, latent_channels, bias=False)
        self.cross_attn = FLiToPerceiverAttention(dim, dim, heads, context_dim=latent_channels)
        self.cross_norm = nn.LayerNorm(dim, eps=1e-6)
        self.cross_ff = FLiToPackedSwiGLU(dim, dim * mlp_ratio, bias=mlp_bias)
        self.norms1 = nn.ModuleList([nn.LayerNorm(dim, eps=1e-6) for _ in range(num_self_attention)])
        self.attns = nn.ModuleList([FLiToPerceiverAttention(dim, dim, heads) for _ in range(num_self_attention)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(dim, eps=1e-6) for _ in range(num_self_attention)])
        self.ffs = nn.ModuleList(
            [FLiToPackedSwiGLU(dim, dim * mlp_ratio, bias=mlp_bias) for _ in range(num_self_attention)]
        )

    def forward(self, queries: torch.Tensor, latents: torch.Tensor, partitions) -> torch.Tensor:
        context = self.context_proj(latents)
        queries = queries + self.cross_attn(queries[None], context[None])[0]
        queries = queries + self.cross_ff(self.cross_norm(queries))
        for norm1, attn, norm2, ff, partition in zip(self.norms1, self.attns, self.norms2, self.ffs, partitions):
            queries = queries + windowed_self_attention(attn, norm1(queries), partition)
            queries = queries + ff(norm2(queries))
        return queries


class FLiToGaussianDecoder(ModelMixin, ConfigMixin):
    """
    Decodes LiTo latent tokens into 3D Gaussians at given voxel centers: `gaussians_per_voxel` Gaussians per occupied
    voxel, each offset from its voxel center by at most `offset_scale`.

    The voxels attend to all latent tokens of their object, then to each other inside cubic windows of side
    `window_size`; every second self-attention layer shifts the windows by half their size.
    """

    _no_split_modules = ["FLiToGaussianDecoderBlock"]

    @register_to_config
    def __init__(
        self,
        latent_channels: int = 32,
        hidden_dim: int = 512,
        num_layers: int = 6,
        num_attention_heads: int = 8,
        num_self_attention: int = 2,
        mlp_ratio: int = 4,
        num_pos_freqs: int = 32,
        max_pos_freq_log2: float = 12.0,
        gaussians_per_voxel: int = 64,
        sh_degree: int = 3,
        window_size: float = 0.25,
        offset_scale: float = 0.05,
        scale_max: float = 0.01,
        scale_min: float = 0.001,
        opacity_bias: float = 0.1,
    ):
        super().__init__()
        self.pos_embed = FLiToFourierEmbedding(
            num_freqs=num_pos_freqs, min_freq_log2=0, max_freq_log2=max_pos_freq_log2, include_input=False
        )
        self.query_proj = nn.Linear(3 + self.pos_embed.out_dim, hidden_dim)
        self.query_head = FLiToOutputHead(hidden_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                FLiToGaussianDecoderBlock(
                    hidden_dim, latent_channels, num_attention_heads, num_self_attention, mlp_ratio
                )
                for _ in range(num_layers)
            ]
        )
        num_sh = (sh_degree + 1) ** 2
        # per Gaussian: offset (3), quaternion (4), scale logit (3) | opacity logit (1), SH coefficients (num_sh * 3)
        self.shape_head = FLiToOutputHead(hidden_dim, 10 * gaussians_per_voxel)
        self.color_head = FLiToOutputHead(hidden_dim, (1 + num_sh * 3) * gaussians_per_voxel)

    def forward(self, latents: torch.Tensor, voxels: List[torch.Tensor]) -> List[FLiToGaussians]:
        """
        Args:
            latents: `(batch, num_latents, latent_channels)` unnormalized LiTo latent tokens.
            voxels: per batch item, `(num_voxels, 3)` occupied voxel centers in [-1, 1].

        Returns:
            One `FLiToGaussians` per batch item, Gaussians grouped by voxel in the order of `voxels`.
        """
        config = self.config
        k = config.gaussians_per_voxel
        outputs = []
        # Each object has its own number of voxels, so the batch items are decoded one at a time.
        for item_latents, item_voxels in zip(latents.to(self.dtype), voxels):
            queries = self.query_proj(torch.cat([item_voxels, self.pos_embed(item_voxels)], dim=-1).to(self.dtype))
            queries = self.query_head(queries)

            partitions = [
                window_partition(item_voxels, config.window_size, 0.5 * (i % 2) * config.window_size)
                for i in range(config.num_self_attention)
            ]
            for block in self.blocks:
                queries = block(queries, item_latents, partitions)

            num_voxels = item_voxels.shape[0]
            shape = self.shape_head(queries).reshape(num_voxels, k, 10)
            color = self.color_head(queries).reshape(num_voxels, k, -1)

            offsets, quaternions, scale_logits = shape.split([3, 4, 3], dim=-1)
            xyz = (offsets.sigmoid() * 2 - 1) * config.offset_scale + item_voxels[:, None]
            rotations = torch.nn.functional.normalize(quaternions, dim=-1)
            scales = ((scale_logits.sigmoid() * config.scale_max) ** 2 + config.scale_min**2).sqrt()
            opacities = (color[..., :1] + config.opacity_bias).sigmoid()
            sh = color[..., 1:].reshape(num_voxels, k, (config.sh_degree + 1) ** 2, 3)

            outputs.append(
                FLiToGaussians(
                    xyz=xyz.reshape(-1, 3),
                    scales=scales.reshape(-1, 3),
                    rotations=rotations.reshape(-1, 4),
                    opacities=opacities.reshape(-1, 1),
                    sh=sh.reshape(num_voxels * k, -1, 3),
                )
            )
        return outputs


# ======== mesh_decoder_flito.py ========

# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0. See the LICENSE and NOTICE files in this repository.
#
# A from-scratch implementation of the LiTo tokenizer's mesh decoder (Apple,
# https://github.com/apple-aiml-research/ml-flito), whose sparse upsampling follows the subdivide blocks of TRELLIS
# (Microsoft, https://github.com/microsoft/TRELLIS, MIT), written to reproduce its computations; no code is taken from
# either repository.






# The 8 children of a voxel at twice the resolution, in the order (x, y, z) lexicographic.
CHILD_OFFSETS = torch.tensor([[x, y, z] for x in range(2) for y in range(2) for z in range(2)])


class FLiToSubmanifoldConv3d(nn.Module):
    """3x3x3 convolution evaluated only at the active voxels, reading only active neighbors (computed in float32)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, 3, 3, 3))
        self.bias = nn.Parameter(torch.empty(out_channels))

    def forward(self, feats: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feats: `(num_voxels, in_channels)` float32.
            neighbors: `(27, num_voxels)` row of each voxel's neighbor at offset (dx, dy, dz), -1 where inactive.
        """
        weight = self.weight.float()
        out = feats.new_zeros(feats.shape[0], weight.shape[0])
        for offset, rows in enumerate(neighbors):
            found = rows >= 0
            dx, dy, dz = offset // 9, offset // 3 % 3, offset % 3
            out[found] += feats[rows[found]] @ weight[:, :, dx, dy, dz].t()
        return out + self.bias.float()


def voxel_neighbors(coords: torch.Tensor, resolution: int) -> torch.Tensor:
    """`(num_voxels, 3)` voxels of a resolution^3 grid -> `(27, num_voxels)` neighbor rows (-1 where inactive)."""
    index = torch.full((resolution + 2,) * 3, -1, dtype=torch.long, device=coords.device)
    shifted = coords.long() + 1
    index[shifted[:, 0], shifted[:, 1], shifted[:, 2]] = torch.arange(coords.shape[0], device=coords.device)
    offsets = torch.tensor(
        [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)], device=coords.device
    )
    neighbors = shifted[None] + offsets[:, None]
    return index[neighbors[..., 0], neighbors[..., 1], neighbors[..., 2]]


def group_norm(norm: nn.GroupNorm, feats: torch.Tensor) -> torch.Tensor:
    """GroupNorm over all the voxels of one object, in float32."""
    out = F.group_norm(feats.t()[None], norm.num_groups, norm.weight.float(), norm.bias.float(), norm.eps)
    return out[0].t()


class FLiToSubdivideBlock3d(nn.Module):
    """Norm and SiLU, split each voxel into its 8 children, then a residual pair of 3x3x3 convolutions."""

    def __init__(self, in_channels: int, out_channels: int, num_groups: int = 32):
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups, in_channels, eps=1e-5)
        self.conv1 = FLiToSubmanifoldConv3d(in_channels, out_channels)
        self.norm2 = nn.GroupNorm(num_groups, out_channels, eps=1e-5)
        self.conv2 = FLiToSubmanifoldConv3d(out_channels, out_channels)
        self.skip = nn.Linear(in_channels, out_channels)

    def forward(self, feats: torch.Tensor, coords: torch.Tensor, resolution: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            feats: `(num_voxels, in_channels)` float32.
            coords: `(num_voxels, 3)` voxels of a resolution^3 grid.

        Returns:
            `(8 * num_voxels, out_channels)` features and their voxels of the (2 * resolution)^3 grid; the children of
            voxel i are rows 8 i to 8 i + 7.
        """
        coords = (coords[:, None] * 2 + CHILD_OFFSETS.to(coords)[None]).reshape(-1, 3)
        neighbors = voxel_neighbors(coords, 2 * resolution)

        hidden_states = F.silu(group_norm(self.norm1, feats)).repeat_interleave(8, dim=0)
        hidden_states = self.conv1(hidden_states, neighbors)
        hidden_states = self.conv2(F.silu(group_norm(self.norm2, hidden_states)), neighbors)
        skip = F.linear(feats.repeat_interleave(8, dim=0), self.skip.weight.float(), self.skip.bias.float())
        return hidden_states + skip, coords


class FLiToMeshDecoder(ModelMixin, ConfigMixin):
    """
    Decodes LiTo latent tokens into FlexiCubes features on a fine grid: the occupied voxels of the 64^3 grid attend to
    the latent tokens (as in the Gaussian decoder), then each is split twice into 8 children, to 256^3, with sparse
    3x3x3 convolutions. Every fine voxel gets `out_channels` FlexiCubes features (corner SDFs, corner offsets, corner
    colors and normals, and the cube weights).
    """

    _no_split_modules = ["FLiToGaussianDecoderBlock"]

    @register_to_config
    def __init__(
        self,
        latent_channels: int = 32,
        hidden_dim: int = 512,
        num_layers: int = 6,
        num_attention_heads: int = 16,
        num_self_attention: int = 2,
        mlp_ratio: int = 4,
        num_pos_freqs: int = 32,
        max_pos_freq_log2: float = 12.0,
        window_size: float = 0.25,
        upsample_channels: tuple = (128, 64),
        out_channels: int = 101,
    ):
        super().__init__()
        self.pos_embed = FLiToFourierEmbedding(
            num_freqs=num_pos_freqs, min_freq_log2=0, max_freq_log2=max_pos_freq_log2, include_input=False
        )
        self.query_proj = nn.Linear(3 + self.pos_embed.out_dim, hidden_dim)
        self.query_head = FLiToOutputHead(hidden_dim, hidden_dim, mlp_bias=True)
        self.blocks = nn.ModuleList(
            [
                FLiToGaussianDecoderBlock(
                    hidden_dim, latent_channels, num_attention_heads, num_self_attention, mlp_ratio, mlp_bias=True
                )
                for _ in range(num_layers)
            ]
        )
        channels = (hidden_dim,) + tuple(upsample_channels)
        self.upsample = nn.ModuleList(
            [FLiToSubdivideBlock3d(channels[i], channels[i + 1]) for i in range(len(upsample_channels))]
        )
        self.proj_out = nn.Linear(channels[-1], out_channels)

    def forward(
        self, latents: torch.Tensor, voxels: List[torch.Tensor], resolution: int = 64
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            latents: `(batch, num_latents, latent_channels)` unnormalized LiTo latent tokens.
            voxels: per batch item, `(num_voxels, 3)` occupied voxels (i, j, k) along (x, y, z) of the resolution^3
                grid.

        Returns:
            Per batch item, `(num_voxels * 4^len(upsample_channels), 3)` fine voxels (i, j, k) and their
            `(..., out_channels)` float32 FlexiCubes features.
        """
        config = self.config
        outputs = []
        # Each object has its own number of voxels, so the batch items are decoded one at a time.
        for item_latents, item_voxels in zip(latents.to(self.dtype), voxels):
            centers = (item_voxels.float() + 0.5) * (2.0 / resolution) - 1
            queries = self.query_proj(torch.cat([centers, self.pos_embed(centers)], dim=-1).to(self.dtype))
            queries = self.query_head(queries)

            partitions = [
                window_partition(centers, config.window_size, 0.5 * (i % 2) * config.window_size)
                for i in range(config.num_self_attention)
            ]
            for block in self.blocks:
                queries = block(queries, item_latents, partitions)

            feats, coords, res = queries.float(), item_voxels, resolution
            for block in self.upsample:
                feats, coords = block(feats, coords, res)
                res *= 2
            feats = F.linear(feats, self.proj_out.weight.float(), self.proj_out.bias.float())
            outputs.append((coords, feats))
        return outputs


# ======== mesh_flito.py ========

# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0. See the LICENSE and NOTICE files in this repository.
#
# Mesh extraction for FLiTo (Apple, https://github.com/apple-aiml-research/ml-flito), written to reproduce the original
# results: the mesh decoder's FlexiCubes features are assembled on the box around the occupied voxels and passed to
# FlexiCubes (flexicubes_flito.py), each vertex is colored from the nearest Gaussians, and the result is written as a
# binary glTF. No code is taken from that repository or from TRELLIS.






# FlexiCubes' corner order of a cube, as (i, j, k) offsets.
CUBE_CORNERS = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]])
SH_C0 = 0.28209479177387814


@dataclass
class FLiToMesh(BaseOutput):
    """
    A triangle mesh of one object, in the LiTo frame (z up, the input camera on the +x side, inside [-1, 1]^3).

    Args:
        vertices: `(num_vertices, 3)` float32 positions.
        faces: `(num_faces, 3)` int64 vertex indices.
        vertex_colors: `(num_vertices, 3)` float32 display (sRGB) colors in [0, 1], or None.
    """

    vertices: torch.Tensor
    faces: torch.Tensor
    vertex_colors: Optional[torch.Tensor] = None

    def save_glb(self, path: str):
        """Write the mesh as a binary glTF 2.0 file: positions, area-weighted vertex normals, vertex colors (converted
        to linear) and one double-sided material. glTF is y up, so (x, y, z) is stored as (x, z, -y); importers that
        convert to z up (e.g. Blender) give back the LiTo frame."""
        vertices = self.vertices.detach().float().cpu().numpy()
        vertices = np.stack([vertices[:, 0], vertices[:, 2], -vertices[:, 1]], axis=1)
        faces = self.faces.detach().cpu().numpy().astype(np.uint32)
        buffers = [vertices, vertex_normals(vertices, faces)]
        if self.vertex_colors is not None:
            srgb = self.vertex_colors.detach().double().clamp(0, 1).cpu().numpy()
            linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
            buffers.append(np.concatenate([linear, np.ones((len(vertices), 1))], axis=1).astype(np.float32))
            base_color = [1.0, 1.0, 1.0, 1.0]
        else:
            base_color = [0.48, 0.48, 0.48, 1.0]
        buffers.append(faces.reshape(-1))

        blob, views, accessors = b"", [], []
        for array in buffers:
            blob += b"\x00" * (-len(blob) % 4)
            is_index = array.dtype == np.uint32
            views.append(
                {
                    "buffer": 0,
                    "byteOffset": len(blob),
                    "byteLength": array.nbytes,
                    "target": 34963 if is_index else 34962,
                }
            )
            blob += np.ascontiguousarray(array).tobytes()
            accessor = {
                "bufferView": len(views) - 1,
                "componentType": 5125 if is_index else 5126,
                "count": int(array.shape[0]),
                "type": "SCALAR" if array.ndim == 1 else {3: "VEC3", 4: "VEC4"}[array.shape[1]],
            }
            if len(accessors) == 0:
                accessor.update(min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist())
            accessors.append(accessor)
        blob += b"\x00" * (-len(blob) % 4)

        attributes = {"POSITION": 0, "NORMAL": 1}
        if self.vertex_colors is not None:
            attributes["COLOR_0"] = 2
        gltf = {
            "asset": {"version": "2.0", "generator": "flito_custom_blocks"},
            "buffers": [{"byteLength": len(blob)}],
            "bufferViews": views,
            "accessors": accessors,
            "materials": [
                {
                    "pbrMetallicRoughness": {
                        "baseColorFactor": base_color,
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.8,
                    },
                    "doubleSided": True,
                }
            ],
            "meshes": [{"primitives": [{"attributes": attributes, "indices": len(accessors) - 1, "material": 0}]}],
            "nodes": [{"mesh": 0}],
            "scenes": [{"nodes": [0]}],
            "scene": 0,
        }
        header = json.dumps(gltf, separators=(",", ":")).encode()
        header += b" " * (-len(header) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(header) + 8 + len(blob)))
            f.write(struct.pack("<II", len(header), 0x4E4F534A) + header)
            f.write(struct.pack("<II", len(blob), 0x004E4942) + blob)


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted unit vertex normals; (0, 0, 1) for a vertex without area."""
    v = vertices.astype(np.float64)
    f = faces.astype(np.int64)
    face_normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    normals = np.zeros_like(v)
    for corner in range(3):
        np.add.at(normals, f[:, corner], face_normals)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(length > 0, normals / np.maximum(length, 1e-300), np.array([0.0, 0.0, 1.0]))
    return normals.astype(np.float32)


@torch.no_grad()
def extract_mesh(coords: torch.Tensor, feats: torch.Tensor, resolution: int, extent: float = 2.0):
    """
    FlexiCubes mesh from the mesh decoder's output for one object.

    The features are per fine voxel: 8 corner SDFs, 8 corner offsets (3 each), 21 cube weights, 8 corner colors and
    normals (6 each). Corners shared by several voxels take the mean of their values; outside the voxels the SDF is +1
    (outside) and the weights are zero, so FlexiCubes only needs the box around the voxels, plus 2 cubes of margin
    (surface cubes reach 1 cube out, and FlexiCubes' ambiguity check looks 1 cube further).

    Args:
        coords: `(num_voxels, 3)` voxels (i, j, k) of the resolution^3 grid.
        feats: `(num_voxels, 101)` FlexiCubes features.
        resolution: side of the grid.
        extent: side of the cube the grid spans, centered on the origin.

    Returns:
        `(num_vertices, 3)` float32 positions and `(num_faces, 3)` int64 faces.
    """
    device = feats.device
    coords = coords.long()
    feats = feats.float()
    sdf = feats[:, 0:8].reshape(-1, 8, 1) - 1.0 / resolution
    deform = feats[:, 8:32].reshape(-1, 8, 3)
    weights = feats[:, 32:53]
    color = feats[:, 53:101].reshape(-1, 8, 6)
    corner_attrs = torch.cat([sdf, deform, color], dim=-1)

    corners = (coords[:, None] + CUBE_CORNERS.to(coords)[None]).reshape(-1, 3)
    corners, inverse = torch.unique(corners, dim=0, return_inverse=True)
    channels = corner_attrs.shape[-1]
    corner_attrs = torch.zeros(corners.shape[0], channels, device=device).scatter_reduce(
        0, inverse[:, None].expand(-1, channels), corner_attrs.reshape(-1, channels), reduce="mean", include_self=False
    )

    low = (coords.min(dim=0).values - 2).clamp(min=0)
    high = (coords.max(dim=0).values + 2).clamp(max=resolution - 1)
    cube_shape = (high - low + 1).tolist()
    vertex_shape = [size + 1 for size in cube_shape]

    grid_attrs = torch.zeros(vertex_shape + [channels], device=device)
    grid_attrs[..., 0] = 1
    local = corners - low
    grid_attrs[local[:, 0], local[:, 1], local[:, 2]] = corner_attrs
    grid_attrs = grid_attrs.reshape(-1, channels)
    grid_weights = torch.zeros(cube_shape + [weights.shape[-1]], device=device)
    local = coords - low
    grid_weights[local[:, 0], local[:, 1], local[:, 2]] = weights
    grid_weights = grid_weights.reshape(-1, weights.shape[-1])

    axes = [torch.arange(size, device=device) for size in vertex_shape]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3) + low
    positions = (grid / resolution - 0.5 + (1 - 1e-8) / (resolution * 2) * torch.tanh(grid_attrs[:, 1:4])) * extent
    vertex_ids = torch.arange(grid.shape[0], device=device).reshape(vertex_shape)
    first_corner = vertex_ids[: cube_shape[0], : cube_shape[1], : cube_shape[2]].reshape(-1)
    corner_offsets = CUBE_CORNERS.to(device)
    corner_offsets = (corner_offsets[:, 0] * vertex_shape[1] + corner_offsets[:, 1]) * vertex_shape[
        2
    ] + corner_offsets[:, 2]

    vertices, faces, _, _ = FlexiCubes(device=device)(
        voxelgrid_vertices=positions,
        scalar_field=grid_attrs[:, 0],
        cube_idx=first_corner[:, None] + corner_offsets[None],
        resolution=cube_shape,
        beta=grid_weights[:, :12],
        alpha=grid_weights[:, 12:20],
        gamma_f=grid_weights[:, 20],
        voxelgrid_colors=grid_attrs[:, 4:],
        training=False,
    )
    return vertices, faces.long()


@torch.no_grad()
def nearest_gaussian_colors(
    vertices: torch.Tensor, xyz: torch.Tensor, sh: torch.Tensor, opacities: torch.Tensor, num_neighbors: int = 8
) -> torch.Tensor:
    """
    Each vertex's color: the mean of its `num_neighbors` nearest Gaussians' base colors (the degree-0 spherical
    harmonic), weighted by opacity / (distance + 1e-3).

    The neighbors are found exactly with a uniform grid: the Gaussians of the cells around a vertex are candidates, and a
    vertex whose farthest neighbor is not guaranteed by the cells searched is searched again with a wider ring.

    Args:
        vertices: `(num_vertices, 3)`.
        xyz: `(num_gaussians, 3)` centers.
        sh: `(num_gaussians, num_sh, 3)` spherical-harmonic coefficients.
        opacities: `(num_gaussians, 1)` in [0, 1].

    Returns:
        `(num_vertices, 3)` float32 colors in [0, 1].
    """
    k = min(num_neighbors, xyz.shape[0])
    vertices, xyz = vertices.float(), xyz.float()
    cell = 2.0 / 128
    lower = torch.minimum(vertices.min(0).values, xyz.min(0).values)
    gauss_cells = ((xyz - lower) / cell).long()
    size = int(torch.maximum(((vertices - lower) / cell).long().max(), gauss_cells.max())) + 1
    gauss_keys = (gauss_cells[:, 0] * size + gauss_cells[:, 1]) * size + gauss_cells[:, 2]
    order = torch.argsort(gauss_keys)
    sorted_keys = gauss_keys[order]

    neighbor_idx = torch.empty(vertices.shape[0], k, dtype=torch.long, device=vertices.device)
    pending = torch.arange(vertices.shape[0], device=vertices.device)
    ring = 1
    while pending.numel() > 0:
        offsets = torch.arange(-ring, ring + 1, device=vertices.device)
        offsets = torch.stack(torch.meshgrid(offsets, offsets, offsets, indexing="ij"), dim=-1).reshape(-1, 3)
        found = torch.zeros(pending.numel(), dtype=torch.bool, device=vertices.device)
        for chunk in torch.split(torch.arange(pending.numel(), device=vertices.device), 16384):
            points = vertices[pending[chunk]]
            cells = ((points - lower) / cell).long()[:, None] + offsets[None]
            valid = ((cells >= 0) & (cells < size)).all(-1)
            keys = (cells[..., 0] * size + cells[..., 1]) * size + cells[..., 2]
            start = torch.searchsorted(sorted_keys, keys)
            count = torch.where(valid, torch.searchsorted(sorted_keys, keys, right=True) - start, 0)
            total = count.sum(1)
            # candidate pairs (vertex, Gaussian), vertex-major
            pair_vertex = torch.repeat_interleave(torch.arange(points.shape[0], device=points.device), total)
            cell_of_pair = torch.repeat_interleave(start.reshape(-1), count.reshape(-1))
            first = torch.repeat_interleave(torch.cumsum(count.reshape(-1), 0) - count.reshape(-1), count.reshape(-1))
            pair_gauss = order[cell_of_pair + torch.arange(cell_of_pair.numel(), device=points.device) - first]
            dist = (points[pair_vertex] - xyz[pair_gauss]).norm(dim=-1)
            # k nearest per vertex: sort by (vertex, distance)
            rank = torch.argsort(dist)
            rank = rank[torch.argsort(pair_vertex[rank], stable=True)]
            starts = torch.cumsum(total, 0) - total
            enough = total >= k
            slots = starts[enough][:, None] + torch.arange(k, device=points.device)[None]
            nearest = pair_gauss[rank[slots]]
            kth = dist[rank[slots[:, -1]]]
            # exact when the k-th distance is within the searched cells (at least `ring` cells around the vertex)
            local = (points[enough] - lower) / cell
            margin = torch.minimum(local - local.floor(), local.floor() + 1 - local).min(-1).values + (ring - 1)
            exact = kth <= margin * cell
            rows = chunk[enough][exact]
            neighbor_idx[pending[rows]] = nearest[exact]
            found[rows] = True
        pending = pending[~found]
        ring += 1

    dist = (vertices[:, None].double() - xyz[neighbor_idx].double()).norm(dim=-1)
    weight = opacities.reshape(-1)[neighbor_idx].double() / (dist + 1e-3)
    rgb = (sh[:, 0].float() * SH_C0 + 0.5).clamp(0, 1)[neighbor_idx].double()
    color = (weight[..., None] * rgb).sum(1) / weight.sum(1, keepdim=True).clamp(min=1e-8)
    return color.float()


# ======== encoders.py ========

# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0. See the LICENSE and NOTICE files in this repository.
#
# The image preparation reproduces the FLiTo demo's (Apple, https://github.com/apple-aiml-research/ml-flito): crop
# around the image center to fit the object, pad, and area-resize the premultiplied RGB and alpha.





# The image adapter's learned patch embedding fixes the conditioning image at 518 x 518 (37 x 37 patches of 14).
RESOLUTION = 518


def crop_box(alpha: np.ndarray, fill_ratio: float):
    """Square crop centered on the image center that holds the object (alpha > 0.8) at `fill_ratio` of its
    side. Returns the crop corners clipped to the image and the zero padding that makes it square again."""
    h, w = alpha.shape
    rows = np.where((alpha > 0.8).any(axis=1))[0]
    cols = np.where((alpha > 0.8).any(axis=0))[0]
    if rows.size == 0:
        raise ValueError("The image's alpha channel is empty: FLiTo needs an RGBA image with the object cut out.")
    center_x, center_y = w / 2, h / 2
    half = max(abs(cols[-1] - center_x), abs(cols[0] - center_x), abs(rows[-1] - center_y), abs(rows[0] - center_y))
    bbox_size = half * 2
    crop_size = int(bbox_size / fill_ratio)
    pad = (crop_size - bbox_size) * 0.5
    x1 = int(center_x - bbox_size / 2 - pad)
    y1 = int(center_y - bbox_size / 2 - pad)
    x2, y2 = x1 + crop_size, y1 + crop_size
    padding = (max(0, -y1), max(0, y2 - h), max(0, -x1), max(0, x2 - w))
    return (max(0, x1), max(0, y1), min(w, x2), min(h, y2)), padding


def area_weights(src: int, dst: int) -> np.ndarray:
    """`(dst, src)` weights of an area resize along one axis, as OpenCV's `INTER_AREA` computes them (the original
    preprocessing uses it): the exact overlap of each source pixel when shrinking, linear interpolation between
    neighbors when enlarging. The weights are rounded to float32 like OpenCV's, so the results match it exactly; the
    generator is sensitive enough for last-bit input differences to show in its output."""
    weights = np.zeros((dst, src))
    scale = src / dst
    if scale >= 1:
        for i in range(dst):
            start, end = i * scale, (i + 1) * scale
            for j in range(int(np.floor(start)), min(int(np.ceil(end)), src)):
                weights[i, j] = min(end, j + 1) - max(start, j)
        return (weights / scale).astype(np.float32).astype(np.float64)
    inv_scale = dst / src
    for i in range(dst):
        j = int(np.floor(i * scale))
        frac = np.float32((i + 1) - (j + 1) * inv_scale)
        frac = np.float32(0) if frac <= 0 else frac - np.float32(np.floor(frac))
        weights[i, min(j, src - 1)] += np.float32(1) - frac
        weights[i, min(j + 1, src - 1)] += frac
    return weights


def area_resize(image: np.ndarray, size: int) -> np.ndarray:
    """`(h, w, ...)` -> `(size, size, ...)` area resize."""
    h, w = image.shape[:2]
    rows = np.tensordot(area_weights(h, size), image, axes=(1, 0))
    return np.moveaxis(np.tensordot(area_weights(w, size), rows, axes=(1, 1)), 0, 1)


def prepare_rgba(image: PIL.Image.Image, fill_ratio: float) -> np.ndarray:
    """An RGBA image -> `(518, 518, 4)` float32 straight RGBA in [0, 1], the object centered."""
    image = PIL.ImageOps.exif_transpose(image)
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        raise ValueError(
            f"FLiTo needs an RGBA image with the background removed (got mode {image.mode!r}). Cut the object out "
            "first, e.g. with a background-removal model, and pass the RGBA result."
        )
    rgba = np.array(image.convert("RGBA"))
    (x1, y1, x2, y2), (top, bottom, left, right) = crop_box(rgba[..., 3] / 255.0, fill_ratio)
    rgba = np.pad(rgba[y1:y2, x1:x2], ((top, bottom), (left, right), (0, 0)))

    alpha = rgba[..., 3] / 255.0
    premultiplied = rgba[..., :3] / 255.0 * alpha[..., None]
    premultiplied = area_resize(premultiplied, RESOLUTION)
    alpha = np.clip(area_resize(alpha, RESOLUTION), 0.0, 1.0)
    straight = np.divide(
        premultiplied, alpha[..., None], out=np.zeros_like(premultiplied), where=alpha[..., None] >= 1.0 / 255.0
    )
    return np.concatenate([np.clip(straight, 0.0, 1.0), alpha[..., None]], axis=-1).astype(np.float32)


# ======== decoders.py ========

# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0. See the LICENSE and NOTICE files in this repository.
#
# The LiTo tokenizer's Gaussian decoding (Apple, https://github.com/apple-aiml-research/ml-flito), reimplemented:
# latent tokens -> 16^3 sparse-structure latent -> 64^3 occupancy (TRELLIS's decoder) -> Gaussians per occupied voxel.





def occupied_voxel_centers(occupancy: torch.Tensor) -> list:
    """`(batch, 64, 64, 64)` bool grid with axes (z, y, x) -> per item `(num_voxels, 3)` xyz centers in [-1, 1],
    ordered by x, then y, then z."""
    res = occupancy.shape[-1]
    centers = []
    for grid in occupancy:
        ijk = torch.nonzero(grid.permute(2, 1, 0))
        centers.append((ijk.float() + 0.5) * (2.0 / res) - 1)
    return centers



# ---- oracle_pipeline: the bodies of the blocks' __call__ (encoders.py, denoise.py, decoders.py), one image ----
LATENT_MEAN, LATENT_STD = 0.0661, 1.6464


@torch.no_grad()
def oracle_pipeline(parts: dict, image: PIL.Image.Image, latents: torch.Tensor, fill_ratio: float = 0.8, occupancy_threshold: float = 0.5,
                    use_mesh: bool = False, num_inference_steps: int = 1):
    encoder, adapter, transformer = parts["image_encoder"], parts["image_adapter"], parts["transformer"]
    # FLiToImageInputStep
    cond_rgba = torch.from_numpy(np.stack([prepare_rgba(image, fill_ratio)])).permute(0, 3, 1, 2).contiguous()
    # FLiToImageEncodeStep
    rgba = cond_rgba.float().to(latents.device)
    alpha = rgba[:, 3:4]
    pixel_values = adapter.normalize(rgba[:, :3] * alpha)
    hidden_states = encoder(pixel_values=pixel_values.to(encoder.dtype), output_hidden_states=True).hidden_states
    image_embeds = adapter(list(hidden_states), pixel_values, alpha)
    # FLiToMeanFlowDenoiseStep
    latents = latents.to(torch.float32)
    image_embeds = image_embeds.to(transformer.dtype)
    timesteps = torch.linspace(0, 1, num_inference_steps + 1, device=latents.device)
    for i in range(num_inference_steps):
        t_start, t_end = timesteps[i : i + 1], timesteps[i + 1 : i + 2]
        velocity = transformer(hidden_states=latents.to(transformer.dtype), encoder_hidden_states=image_embeds, timestep=t_start,
                               timestep_end=t_end, return_dict=False)[0]
        latents = latents + (t_end - t_start) * velocity.float()
    # FLiToDecodeGaussiansStep
    voxel_decoder, occupancy_decoder, gaussian_decoder = parts["voxel_decoder"], parts["occupancy_decoder"], parts["gaussian_decoder"]
    lat = latents.float() * LATENT_STD + LATENT_MEAN
    structure = voxel_decoder(lat.to(voxel_decoder.dtype))
    logits = occupancy_decoder(structure).float()
    occupancy = logits[:, 0].sigmoid() >= occupancy_threshold
    voxels = occupied_voxel_centers(occupancy)
    if any(v.shape[0] == 0 for v in voxels):  # the port raises here; the tests probe the latents with such a threshold
        return {"cond_rgba": cond_rgba, "image_embeds": image_embeds, "latents": latents, "occupancy": occupancy}
    gaussians = gaussian_decoder(lat.to(gaussian_decoder.dtype), voxels)
    out = {"cond_rgba": cond_rgba, "image_embeds": image_embeds, "latents": latents, "occupancy": occupancy, "gaussians": gaussians}
    if use_mesh:
        # FLiToDecodeMeshStep
        mesh_voxel_decoder, mesh_decoder = parts["mesh_voxel_decoder"], parts["mesh_decoder"]
        structure = mesh_voxel_decoder(lat.to(mesh_voxel_decoder.dtype))
        logits = occupancy_decoder(structure).float()
        occ = logits[:, 0].sigmoid() >= occupancy_threshold
        cells = [torch.nonzero(grid.permute(2, 1, 0)) for grid in occ]
        features = mesh_decoder(lat.to(mesh_decoder.dtype), cells)
        resolution = occ.shape[-1] * 2 ** len(mesh_decoder.config.upsample_channels)
        meshes = []
        for (coords, feats), g in zip(features, gaussians):
            vertices, faces = extract_mesh(coords, feats, resolution)
            colors = nearest_gaussian_colors(vertices, g.xyz, g.sh, g.opacities)
            meshes.append(FLiToMesh(vertices=vertices, faces=faces, vertex_colors=colors))
        out.update(mesh_occupancy=occ, features=features, mesh=meshes)
    return out
