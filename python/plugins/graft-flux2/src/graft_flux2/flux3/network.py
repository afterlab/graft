"""The FLUX 3 transformer from single files: config from the tensors, BFL names converted to diffusers names, bf16
safetensors and GGUF kept in their storage format.

The network is diffusers' `Flux3Transformer2DModel` (Apache-2.0, black-forest-labs/flux-3-image-klein and diffusers 0.43
`transformer_flux3.py`): three token modes (image, reference images, text) each run their own 5 mode blocks with attention
restricted to the mode, then 28 joint single blocks over [text, image, references]; per-token modulation (the image at the
flow time, references and text at time 0), 4-axis RoPE (t, h, w, l) theta 10000, QK norm and RoPE in float32. The
step-distilled checkpoints are flow maps: a second timestep embedder (`ref_time_in` -> `target_timestep_embedder`) adds
the time each step jumps to. The forward is re-written for Graft's call sites (seam SM17): every block loop runs through
`graft_core.patches.run_blocks` (points `flux3.txt.block.<i>.post`, `flux3.image.block.<i>.post`,
`flux3.cond.block.<i>.post`, `flux3.single.block.<i>.post`, plus `flux3.pre_blocks`) and every attention goes through
`graft_core.components.attention.attention`; the arithmetic is the stock one, in the same order.

Sizes come from the tensors (width, heads from the QK-norm width, mode / single block counts, MLP ratio, text width, flow
map or not); the rotary layout (four axes of 32, theta 10000) and the norm eps are fixed by the release.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers.transformer_flux3 import Flux3Transformer2DModel, _get_qkv_projections

from graft_core.components.attention import attention
from graft_core.loading.meta import empty_module
from graft_core.loading.quant import QuantReport, load_quantized
from graft_core.loading.state_dict import open_state_dict, read_header, strip_prefixes
from graft_core.patches import PatchContext, point, run_blocks

PREFIXES = ("model.diffusion_model.", "diffusion_model.")
MARKER = "early_stream_modulations.image.lin.weight"  # BFL names (the release and its GGUF repacks)
DIFFUSERS_MARKER = "early_stream_modulations.image.linear.weight"
FLOW_MAP = "ref_time_in.in_layer.weight"
ROPE_AXES = (32, 32, 32, 32)  # t, h, w, l
ROPE_THETA = 10000
EPS = 1e-6
POINTS = ("flux3.pre_blocks", "flux3.txt.block.<i>.post", "flux3.image.block.<i>.post", "flux3.cond.block.<i>.post",
          "flux3.single.block.<i>.post")
KLEIN = (3072, 20480)  # (width, text width) of the released 5.6B klein files


class UnsupportedTransformer(ValueError):
    """The file is not a FLUX 3 transformer."""


@dataclass(frozen=True)
class Flux3FileInfo:
    config: dict[str, Any]  # the diffusers config built from the shapes
    storage: str  # dominant format of the 2-D weights
    formats: dict[str, int]

    @property
    def flow_map(self) -> bool:
        return bool(self.config["flow_map"])

    @property
    def width(self) -> int:
        return int(self.config["num_attention_heads"] * self.config["attention_head_dim"])

    @property
    def text_width(self) -> int:
        return int(self.config["joint_attention_dim"])

    @property
    def variant(self) -> str:
        return "klein" if self.flow_map else "base"

    @property
    def arch(self) -> str:
        """`flux3.klein` (flow map) or `flux3.base`; another size (a tiny test file) is the family root."""
        return f"flux3.{self.variant}" if (self.width, self.text_width) == KLEIN else "flux3"


def diffusers_names(shapes: dict[str, tuple[int, ...]]) -> dict[str, tuple[int, ...]]:
    """The shapes under diffusers names (BFL names converted on meta tensors; diffusers names pass through)."""
    if MARKER not in shapes:
        return dict(shapes)
    probes = {k: torch.empty(v, device="meta") for k, v in shapes.items()}
    return {k: tuple(v.shape) for k, v in convert(probes).items()}


def config_from_shapes(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any]:
    """The diffusers config of the transformer whose (prefix-stripped, BFL- or diffusers-named) tensors have `shapes`."""
    if MARKER not in shapes and DIFFUSERS_MARKER not in shapes:
        raise UnsupportedTransformer(f"no {MARKER}: not a FLUX 3 transformer")
    d = diffusers_names(shapes)
    try:
        dim, in_channels = d["x_embedders.image.weight"]
        cond_in = d["x_embedders.image_cond.weight"][1]
        joint = d["context_embedder.weight"][1]
        head_dim = d["single_transformer_blocks.0.attn.norm_q.weight"][0]
        mlp_in = d["single_transformer_blocks.0.ff.linear_in.weight"][0]
        freq = d["timestep_embedder.linear_1.weight"][1]
    except KeyError as err:
        raise UnsupportedTransformer(f"FLUX 3 marker present but {err.args[0]} is missing") from err
    modes = {k.split(".")[1] for k in d if k.startswith("txt_mode_blocks.")}
    singles = {k.split(".")[1] for k in d if k.startswith("single_transformer_blocks.")}
    if dim % head_dim:
        raise UnsupportedTransformer(f"width {dim} is not a multiple of the head width {head_dim}")
    return {
        "in_channels": int(in_channels), "cond_in_channels": int(cond_in), "num_layers": len(modes), "num_single_layers": len(singles),
        "attention_head_dim": int(head_dim), "num_attention_heads": int(dim // head_dim), "joint_attention_dim": int(joint),
        "timestep_channels": int(freq), "mlp_ratio": mlp_in / 2 / dim, "axes_dims_rope": list(ROPE_AXES), "rope_theta": ROPE_THETA,
        "eps": EPS, "flow_map": "target_timestep_embedder.linear_1.weight" in d,
    }


def inspect_transformer(path: str | Path) -> Flux3FileInfo:
    """Header-only facts (config, storage); refuses anything that is not FLUX 3."""
    tensors, _ = read_header(path)
    table = strip_prefixes(tensors, PREFIXES)
    config = config_from_shapes({k: tuple(v.shape) for k, v in table.items()})
    formats = Counter(_fmt(info.dtype) for info in table.values())
    weights = Counter(_fmt(info.dtype) for info in table.values() if len(info.shape) == 2)
    return Flux3FileInfo(config, weights.most_common(1)[0][0], dict(formats))


class Flux3Attn:
    """diffusers' `Flux3AttnProcessor` (QK norm and RoPE in float32, one cast back) with its attention call on the shared
    call site."""

    def __call__(self, attn, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None, image_rotary_emb: Any = None,
                 **_: Any) -> torch.Tensor:
        query, key, value = _get_qkv_projections(attn, hidden_states)
        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))
        query = attn.norm_q(query.float())
        key = attn.norm_k(key.float())
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        query, key = query.to(value.dtype), key.to(value.dtype)
        hidden_states = attention(query, key, value, mask=attention_mask, layout="bshd")
        hidden_states = hidden_states.flatten(2, 3).to(query.dtype)
        hidden_states = attn.to_out[0](hidden_states)
        return attn.to_out[1](hidden_states)


class Flux3Network(Flux3Transformer2DModel):
    """The FLUX 3 transformer with Graft's block loops and attention call site (module docstring). Module names are the
    diffusers ones, so LoRA targets and quantised loading see the stock layout."""

    def route_attention(self) -> Flux3Network:
        for module in self.modules():
            if hasattr(module, "set_processor") and hasattr(module, "norm_q"):
                module.set_processor(Flux3Attn())
        return self

    def keep_fp32_norms(self) -> Flux3Network:
        """QK norms stay float32 (diffusers' `_keep_in_fp32_modules`): the processor normalises in float32."""
        for name, module in self.named_modules():
            if name.endswith(("norm_q", "norm_k")):
                module.float()
        return self

    def forward(self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor, timestep: torch.Tensor, img_ids: torch.Tensor,
                txt_ids: torch.Tensor, image_cond_hidden_states: torch.Tensor | None = None, image_cond_ids: torch.Tensor | None = None,
                target_timestep: torch.Tensor | None = None, patch_ctx: PatchContext | None = None, **_: Any) -> torch.Tensor:
        """`hidden_states` [B, N, C] image tokens, `encoder_hidden_states` [B, L, D] text, `timestep` [B] in 0..1 (sigma),
        reference tokens [B, M, C] with ids [M, 4], `target_timestep` [B] (flow maps only); returns the velocity of the
        image tokens [B, N, C]."""
        if image_cond_hidden_states is not None and image_cond_ids is None:
            raise ValueError("reference tokens need their position ids")
        if (target_timestep is not None) != bool(self.config.flow_map):
            raise ValueError("a target timestep is required by, and only by, a flow-map (step-distilled) FLUX 3 transformer")
        batch_size, image_seq_len = hidden_states.shape[:2]
        dtype = hidden_states.dtype
        image_temb = self.time_proj(timestep.to(dtype) * 1000)
        image_temb = self.timestep_embedder(image_temb.to(dtype))[:, None, :]
        zero_temb = self.time_proj(torch.zeros(batch_size, device=hidden_states.device, dtype=dtype))
        zero_temb = self.timestep_embedder(zero_temb.to(dtype))[:, None, :]
        if target_timestep is not None:
            target_temb = self.time_proj(target_timestep.to(dtype) * 1000)
            target_temb = self.target_timestep_embedder(target_temb.to(dtype))[:, None, :]
            image_temb = image_temb + target_temb
            zero_temb = zero_temb + target_temb
        image_temb = image_temb.expand(batch_size, image_seq_len, -1)
        zero_temb_act = F.silu(zero_temb)

        txt_temb_act = zero_temb_act.expand(batch_size, encoder_hidden_states.shape[1], -1)
        txt_early_mod = self.early_stream_modulations["txt"](txt_temb_act)
        txt_single_mod = self.single_stream_modulations["txt"](txt_temb_act)
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)
        txt_rope = self.pos_embed(txt_ids)

        image_temb_act = F.silu(image_temb)
        image_early_mod = self.early_stream_modulations["image"](image_temb_act)
        image_single_mod = self.single_stream_modulations["image"](image_temb_act)
        hidden_states = self.x_embedders["image"](hidden_states)
        image_rope = self.pos_embed(img_ids)

        cond = image_cond_hidden_states
        if cond is not None:
            cond_temb_act = zero_temb_act.expand(batch_size, cond.shape[1], -1)
            cond_early_mod = self.early_stream_modulations["image_cond"](cond_temb_act)
            cond_single_mod = self.single_stream_modulations["image_cond"](cond_temb_act)
            cond = self.x_embedders["image_cond"](cond)
            cond_rope = self.pos_embed(image_cond_ids)

        ctx = patch_ctx or PatchContext()
        encoder_hidden_states, hidden_states, cond = point("flux3.pre_blocks", (encoder_hidden_states, hidden_states, cond), ctx)
        encoder_hidden_states = run_blocks("flux3.txt", encoder_hidden_states, ctx, self.txt_mode_blocks,
                                           lambda block, h, _i: block(h, txt_early_mod, txt_rope))
        hidden_states = run_blocks("flux3.image", hidden_states, ctx, self.mode_blocks["image"],
                                   lambda block, h, _i: block(h, image_early_mod, image_rope))
        if cond is not None:
            cond = run_blocks("flux3.cond", cond, ctx, self.mode_blocks["image_cond"], lambda block, h, _i: block(h, cond_early_mod, cond_rope))
            content = torch.cat([hidden_states, cond], dim=1)
            content_mod = torch.cat([image_single_mod, cond_single_mod], dim=1)
            rope = (torch.cat([txt_rope[0], image_rope[0], cond_rope[0]], dim=0), torch.cat([txt_rope[1], image_rope[1], cond_rope[1]], dim=0))
        else:
            content, content_mod = hidden_states, image_single_mod
            rope = (torch.cat([txt_rope[0], image_rope[0]], dim=0), torch.cat([txt_rope[1], image_rope[1]], dim=0))

        def single(block, h, _i):
            return block(hidden_states=h[1], encoder_hidden_states=h[0], temb_mod=content_mod, temb_mod_context=txt_single_mod,
                         image_rotary_emb=rope)

        encoder_hidden_states, content = run_blocks("flux3.single", (encoder_hidden_states, content), ctx, self.single_transformer_blocks,
                                                    single)
        hidden_states = self.norm_out(content[:, :image_seq_len], image_temb)
        return self.proj_out(hidden_states)


def build(config: dict[str, Any]) -> Flux3Network:
    """The network on the meta device, attention routed through the shared call site."""
    return empty_module(lambda: Flux3Network.from_config(config)).route_attention()


def convert(state: dict[str, Any]) -> dict[str, Any]:
    """BFL names to diffusers names (the release's training-only REPA heads dropped); diffusers names pass through."""
    from diffusers.loaders.single_file_utils import convert_flux3_transformer_checkpoint_to_diffusers

    if MARKER not in state:
        return dict(state)
    return convert_flux3_transformer_checkpoint_to_diffusers(state)


def load_transformer(path: str | Path, *, device: str | torch.device, compute_dtype: torch.dtype = torch.bfloat16,
                     storage: torch.dtype | None = None) -> tuple[Flux3Network, Flux3FileInfo, QuantReport]:
    """Load a FLUX 3 transformer keeping the file's storage format (`storage` re-types plain linear weights; GGUF blocks
    stay quantised); the QK norms are float32."""
    info = inspect_transformer(path)
    state = strip_prefixes(open_state_dict(path), PREFIXES)
    model = build(info.config)
    report = load_quantized(model, convert(state), device=device, compute_dtype=compute_dtype, storage=storage)
    return model.keep_fp32_norms().eval().requires_grad_(False), info, report


_FORMATS = {"F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2", "BF16": "bfloat16", "F16": "float16", "F32": "float32"}


def _fmt(dtype: str) -> str:
    return _FORMATS.get(dtype, dtype)
