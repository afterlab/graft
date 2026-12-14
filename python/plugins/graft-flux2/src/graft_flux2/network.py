"""The FLUX.2 transformer from single files: config from the header's shapes, BFL (reference) names converted to diffusers
names, fp8 / bf16 safetensors and GGUF kept in their storage format.

The network is diffusers' `Flux2Transformer2DModel` (Apache-2.0, black-forest-labs/flux2 and diffusers) with its forward
re-written for Graft's call sites (seam SM17): the double and single block loops run through `graft_core.patches.run_blocks`
(points `flux2.double.block.<i>.post` and `flux2.single.block.<i>.post`, plus `flux2.pre_blocks` before them) and every
attention goes through `graft_core.components.attention.attention`. The KV-cache and gradient-checkpointing paths of the
stock forward are left out; the arithmetic is otherwise the same, in the same order (bit-identical on the SDPA backend).

Sizes come from the tensors (hidden width, heads from the q-norm width, double / single block counts, MLP ratio, text width,
guidance embedder present or not); only the rotary layout (four axes of 32, theta 2000) and the norm eps are fixed by the
release. klein 4B is 3072 wide (5 double / 20 single blocks, Qwen3-4B text 7680 = 3 x 2560), klein 9B 4096 wide
(8 / 24, Qwen3-8B text 12288), dev 6144 wide with a guidance embedder.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from diffusers import Flux2Transformer2DModel
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers.transformer_flux2 import _get_qkv_projections

from graft_core.components.attention import attention
from graft_core.loading.meta import empty_module
from graft_core.loading.quant import QuantReport, load_quantized
from graft_core.loading.state_dict import open_state_dict, read_header, strip_prefixes
from graft_core.patches import PatchContext, point, run_blocks

PREFIXES = ("model.diffusion_model.", "diffusion_model.")
MARKER = "double_stream_modulation_img.lin.weight"  # the tensor only FLUX.2 has (FLUX.1 modulates per block)
ROPE_AXES = (32, 32, 32, 32)  # t, h, w, l
ROPE_THETA = 2000
EPS = 1e-6
POINTS = ("flux2.pre_blocks", "flux2.double.block.<i>.post", "flux2.single.block.<i>.post")

# (width, text width, guidance embedder) -> variant
VARIANTS = {(3072, 7680, False): "klein4b", (4096, 12288, False): "klein9b", (6144, 15360, True): "dev"}
TEXT_WIDTH = {"klein4b": 7680, "klein9b": 12288, "dev": 15360}
TEXT_ENCODER = {"klein4b": "Qwen3-4B", "klein9b": "Qwen3-8B", "dev": "Mistral Small 3.1"}


class UnsupportedTransformer(ValueError):
    """The file is not a FLUX.2 transformer."""


@dataclass(frozen=True)
class Flux2FileInfo:
    variant: str  # klein4b | klein9b | dev | <width>w (an unknown size: config from shapes still builds it)
    config: dict[str, Any]  # the diffusers config built from the shapes
    storage: str  # dominant format of the 2-D weights
    formats: dict[str, int]

    @property
    def arch(self) -> str:
        """`flux2.<variant>` for the known sizes; another size (a tiny test file, a future size) is the family root."""
        return f"flux2.{self.variant}" if self.variant in TEXT_WIDTH else "flux2"

    @property
    def guidance(self) -> bool:
        return bool(self.config["guidance_embeds"])

    @property
    def text_width(self) -> int:
        return int(self.config["joint_attention_dim"])


def config_from_shapes(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any]:
    """The diffusers config of the transformer whose (reference-named, prefix-stripped) tensors have `shapes`."""
    if MARKER not in shapes:
        raise UnsupportedTransformer(f"no {MARKER}: not a FLUX.2 transformer")
    try:
        dim, in_channels = shapes["img_in.weight"]
        joint = shapes["txt_in.weight"][1]
        head_dim = shapes["double_blocks.0.img_attn.norm.query_norm.scale"][0]
        mlp_in = shapes["double_blocks.0.img_mlp.0.weight"][0]
        freq = shapes["time_in.in_layer.weight"][1]
        out_channels = shapes["final_layer.linear.weight"][0]
    except KeyError as err:
        raise UnsupportedTransformer(f"FLUX.2 marker present but {err.args[0]} is missing") from err
    doubles = {k.split(".")[1] for k in shapes if k.startswith("double_blocks.")}
    singles = {k.split(".")[1] for k in shapes if k.startswith("single_blocks.")}
    if dim % head_dim:
        raise UnsupportedTransformer(f"width {dim} is not a multiple of the head width {head_dim}")
    return {
        "patch_size": 1, "in_channels": int(in_channels), "out_channels": int(out_channels), "num_layers": len(doubles),
        "num_single_layers": len(singles), "attention_head_dim": int(head_dim), "num_attention_heads": int(dim // head_dim),
        "joint_attention_dim": int(joint), "timestep_guidance_channels": int(freq), "mlp_ratio": mlp_in / 2 / dim,
        "axes_dims_rope": list(ROPE_AXES), "rope_theta": ROPE_THETA, "eps": EPS,
        "guidance_embeds": "guidance_in.in_layer.weight" in shapes,
    }


def variant_of(config: dict[str, Any]) -> str:
    dim = config["num_attention_heads"] * config["attention_head_dim"]
    return VARIANTS.get((dim, config["joint_attention_dim"], bool(config["guidance_embeds"])), f"{dim}w")


def inspect_transformer(path: str | Path) -> Flux2FileInfo:
    """Header-only facts (variant, config, storage); refuses anything that is not FLUX.2."""
    tensors, _ = read_header(path)
    table = strip_prefixes(tensors, PREFIXES)
    config = config_from_shapes({k: tuple(v.shape) for k, v in table.items()})
    formats = Counter(_fmt(info.dtype) for info in table.values())
    weights = Counter(_fmt(info.dtype) for info in table.values() if len(info.shape) == 2)
    return Flux2FileInfo(variant_of(config), config, weights.most_common(1)[0][0], dict(formats))


class Flux2DoubleAttn:
    """diffusers' `Flux2AttnProcessor` (joint text + image attention of a double block) with its attention call on the
    shared call site."""

    def __call__(self, attn, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor | None = None,
                 attention_mask: torch.Tensor | None = None, image_rotary_emb: Any = None, **_: Any):
        query, key, value, encoder_query, encoder_key, encoder_value = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        query = attn.norm_q(query.unflatten(-1, (-1, attn.head_dim)))
        key = attn.norm_k(key.unflatten(-1, (-1, attn.head_dim)))
        value = value.unflatten(-1, (-1, attn.head_dim))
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
        hidden_states = attention(query, key, value, mask=attention_mask, layout="bshd")
        hidden_states = hidden_states.flatten(2, 3).to(query.dtype)
        if encoder_hidden_states is not None:
            encoder_hidden_states, hidden_states = hidden_states.split_with_sizes(
                [encoder_hidden_states.shape[1], hidden_states.shape[1] - encoder_hidden_states.shape[1]], dim=1)
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
        hidden_states = attn.to_out[1](attn.to_out[0](hidden_states))
        return (hidden_states, encoder_hidden_states) if encoder_hidden_states is not None else hidden_states


class Flux2SingleAttn:
    """diffusers' `Flux2ParallelSelfAttnProcessor` (fused QKV + MLP of a single block) on the shared call site."""

    def __call__(self, attn, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None, image_rotary_emb: Any = None,
                 **_: Any) -> torch.Tensor:
        hidden_states = attn.to_qkv_mlp_proj(hidden_states)
        qkv_dim = 3 * attn.inner_dim
        mlp_dim = attn.mlp_hidden_dim * attn.mlp_mult_factor
        local_qkv = hidden_states.shape[-1] * qkv_dim // (qkv_dim + mlp_dim)
        qkv, mlp = torch.split(hidden_states, [local_qkv, hidden_states.shape[-1] - local_qkv], dim=-1)
        query, key, value = qkv.chunk(3, dim=-1)
        query = attn.norm_q(query.unflatten(-1, (-1, attn.head_dim)))
        key = attn.norm_k(key.unflatten(-1, (-1, attn.head_dim)))
        value = value.unflatten(-1, (-1, attn.head_dim))
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        hidden_states = attention(query, key, value, mask=attention_mask, layout="bshd")
        hidden_states = hidden_states.flatten(2, 3).to(query.dtype)
        hidden_states = torch.cat([hidden_states, attn.mlp_act_fn(mlp)], dim=-1)
        return attn.to_out(hidden_states)


class Flux2Network(Flux2Transformer2DModel):
    """The FLUX.2 transformer with Graft's block loop and attention call site (module docstring). Module names are the
    diffusers ones, so LoRA targets and quantised loading see the stock layout."""

    def route_attention(self) -> Flux2Network:
        for block in self.transformer_blocks:
            block.attn.set_processor(Flux2DoubleAttn())
        for block in self.single_transformer_blocks:
            block.attn.set_processor(Flux2SingleAttn())
        return self

    def forward(self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor, timestep: torch.Tensor, img_ids: torch.Tensor,
                txt_ids: torch.Tensor, guidance: torch.Tensor | None = None, patch_ctx: PatchContext | None = None,
                **_: Any) -> torch.Tensor:
        """`hidden_states` [B, N, C] image (+ reference) tokens, `encoder_hidden_states` [B, L, D] text, `timestep` [B] in 0..1
        (sigma), ids [N, 4] / [L, 4]; returns the prediction for every image token [B, N, C]."""
        n_txt = encoder_hidden_states.shape[1]
        timestep = timestep.to(hidden_states.dtype) * 1000
        if guidance is not None:
            guidance = guidance.to(hidden_states.dtype) * 1000
        temb = self.time_guidance_embed(timestep, guidance)
        mod_img = self.double_stream_modulation_img(temb)
        mod_txt = self.double_stream_modulation_txt(temb)
        mod_single = self.single_stream_modulation(temb)
        hidden_states = self.x_embedder(hidden_states)
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)
        img_rope, txt_rope = self.pos_embed(img_ids), self.pos_embed(txt_ids)
        rope = (torch.cat([txt_rope[0], img_rope[0]], dim=0), torch.cat([txt_rope[1], img_rope[1]], dim=0))
        ctx = patch_ctx or PatchContext()
        encoder_hidden_states, hidden_states = point("flux2.pre_blocks", (encoder_hidden_states, hidden_states), ctx)

        def double(block, h, _i):
            return block(hidden_states=h[1], encoder_hidden_states=h[0], temb_mod_img=mod_img, temb_mod_txt=mod_txt, image_rotary_emb=rope)

        def single(block, h, _i):
            return block(hidden_states=h, encoder_hidden_states=None, temb_mod=mod_single, image_rotary_emb=rope)

        encoder_hidden_states, hidden_states = run_blocks("flux2.double", (encoder_hidden_states, hidden_states), ctx,
                                                          self.transformer_blocks, double)
        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
        hidden_states = run_blocks("flux2.single", hidden_states, ctx, self.single_transformer_blocks, single)
        hidden_states = self.norm_out(hidden_states[:, n_txt:, ...], temb)
        return self.proj_out(hidden_states)


def build(config: dict[str, Any]) -> Flux2Network:
    """The network on the meta device, attention routed through the shared call site."""
    return empty_module(lambda: Flux2Network.from_config(config)).route_attention()


def convert(state: dict[str, Any]) -> dict[str, Any]:
    """Reference (BFL / ComfyUI) names to diffusers names; a state already in diffusers names passes through."""
    from diffusers.loaders.single_file_utils import convert_flux2_transformer_checkpoint_to_diffusers

    if MARKER not in state:
        return dict(state)
    converted = convert_flux2_transformer_checkpoint_to_diffusers(state)
    if state:  # the converter pops every key it consumes
        raise UnsupportedTransformer(f"unconverted keys: {sorted(state)[:10]}")
    return converted


def load_transformer(path: str | Path, *, device: str | torch.device, compute_dtype: torch.dtype = torch.bfloat16,
                     storage: torch.dtype | None = None) -> tuple[Flux2Network, Flux2FileInfo, QuantReport]:
    """Load a FLUX.2 transformer keeping the file's storage format (`storage` re-types plain linear weights; GGUF blocks
    stay quantised)."""
    info = inspect_transformer(path)
    state = strip_prefixes(open_state_dict(path), PREFIXES)
    model = build(info.config)
    report = load_quantized(model, convert(state), device=device, compute_dtype=compute_dtype, storage=storage)
    return model.eval().requires_grad_(False), info, report


_FORMATS = {"F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2", "BF16": "bfloat16", "F16": "float16", "F32": "float32"}


def _fmt(dtype: str) -> str:
    return _FORMATS.get(dtype, dtype)
