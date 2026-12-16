"""The LTX-2.5 audio-video transformer from single files: diffusers' `LTX2VideoTransformer3DModel` (Apache-2.0, diffusers 0.43
`models/transformers/transformer_ltx2.py`, itself from the Lightricks LTX-2 reference code) built on the meta device, the file's
original (reference) tensor names mapped onto it, GGUF / fp8 / bf16 weights kept in their storage format.

The text connectors (`video_embeddings_connector`, `audio_embeddings_connector`: 8 gated-attention blocks with 128 learnt
registers and 1-D split RoPE, diffusers' `LTX2ConnectorTransformer1d`) live in the DiT file and ride on the network as
`video_connector` / `audio_connector`. Every attention (self, prompt cross, audio-to-video, video-to-audio, connectors) runs
through `graft_core.components.attention.attention` with the per-head gates and split RoPE of the reference; a block listed
in `stg_blocks` returns its self-attention values unattended (spatio-temporal guidance, the reference's perturbed pass).

Sizes come from the tensors (widths, heads from the q-norm width over the release head widths 128 / 64, block count, connector
depth and registers, feed-forward biases, prompt AdaLN, keyframe embedding); the flags the shapes cannot give (split RoPE,
float64 frequencies, causal offset 1, cross timestep scale 1000) come from the file's `config.transformer` metadata block when it
has one, else from the LTX-2.5 release config.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from graft_core.components.attention import attention
from graft_core.loading.quant import QuantReport, load_quantized
from graft_core.loading.state_dict import open_state_dict, read_header, strip_prefixes

PREFIXES = ("model.diffusion_model.", "diffusion_model.")
MARKER = "audio_patchify_proj.weight"  # only the LTX-2.x audio-video DiT has it
HEAD_DIM, AUDIO_HEAD_DIM = 128, 64
CONNECTORS = {"video_embeddings_connector.": "video_connector.", "audio_embeddings_connector.": "audio_connector."}
# reference name -> diffusers name, in order (diffusers' convert_ltx2_transformer_to_diffusers and the LTX-2.3 LoRA renames)
RENAMES = (("audio_patchify_proj", "audio_proj_in"), ("patchify_proj", "proj_in"),
           ("av_ca_video_scale_shift_adaln_single", "av_cross_attn_video_scale_shift"),
           ("av_ca_a2v_gate_adaln_single", "av_cross_attn_video_a2v_gate"),
           ("av_ca_audio_scale_shift_adaln_single", "av_cross_attn_audio_scale_shift"),
           ("av_ca_v2a_gate_adaln_single", "av_cross_attn_audio_v2a_gate"),
           ("scale_shift_table_a2v_ca_video", "video_a2v_cross_attn_scale_shift_table"),
           ("scale_shift_table_a2v_ca_audio", "audio_a2v_cross_attn_scale_shift_table"),
           ("audio_prompt_adaln_single", "audio_prompt_adaln"), ("prompt_adaln_single", "prompt_adaln"),
           (".q_norm.", ".norm_q."), (".k_norm.", ".norm_k."))
# LTX-2.5 release flags (the GGUF's config.transformer block) for files without metadata
RELEASE = {"rope_type": "split", "frequencies_precision": "float64", "positional_embedding_theta": 10000.0,
           "positional_embedding_max_pos": [20, 2048, 2048], "audio_positional_embedding_max_pos": [20],
           "connector_positional_embedding_max_pos": [4096], "timestep_scale_multiplier": 1000, "av_ca_timestep_scale_multiplier": 1000.0,
           "norm_eps": 1e-6, "causal_temporal_positioning": True}


class UnsupportedTransformer(ValueError):
    """The file is not an LTX-2.x audio-video transformer."""


def rename(key: str) -> str | None:
    """A reference (prefix-stripped) tensor name as the module's, or None for tensors the network does not hold."""
    for old, new in CONNECTORS.items():
        if key.startswith(old):
            key = new + key[len(old):].replace("transformer_1d_blocks.", "transformer_blocks.")
            break
    if key.startswith("adaln_single."):
        key = "time_embed." + key[len("adaln_single."):]
    elif key.startswith("audio_adaln_single."):
        key = "audio_time_embed." + key[len("audio_adaln_single."):]
    for old, new in RENAMES:
        key = key.replace(old, new)
    return key


@dataclass(frozen=True)
class LtxFileInfo:
    config: dict[str, Any]  # diffusers LTX2VideoTransformer3DModel kwargs
    connector: dict[str, Any]  # per-connector kwargs (heads, head width, layers, registers, theta, base length, gated)
    storage: str
    formats: dict[str, int]
    version: str  # "2.5", "2.3", "2.0" or "?"
    meta: dict[str, Any]

    @property
    def text_width(self) -> int:
        return int(self.config["cross_attention_dim"])


def _meta_config(meta: dict[str, Any]) -> dict[str, Any]:
    raw = meta.get("config")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = {}
    if not isinstance(raw, dict):
        return {}
    return dict(raw.get("transformer") or raw)


def config_from(shapes: dict[str, tuple[int, ...]], meta: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """(transformer kwargs, connector kwargs) for the prefix-stripped reference-named tensors with `shapes`."""
    if MARKER not in shapes or "patchify_proj.weight" not in shapes:
        raise UnsupportedTransformer(f"no {MARKER}: not an LTX-2.x audio-video transformer")
    cfg = {**RELEASE, **_meta_config(meta or {})}
    try:
        dim, cin = shapes["patchify_proj.weight"]
        adim, acin = shapes["audio_patchify_proj.weight"]
        cout = shapes["proj_out.weight"][0]
        acout = shapes["audio_proj_out.weight"][0]
    except KeyError as err:
        raise UnsupportedTransformer(f"LTX marker present but {err.args[0]} is missing") from err
    blocks = {int(k.split(".")[1]) for k in shapes if k.startswith("transformer_blocks.")}
    head = int(cfg.get("attention_head_dim") or HEAD_DIM)
    ahead = int(cfg.get("audio_attention_head_dim") or AUDIO_HEAD_DIM)
    if dim % head or adim % ahead:
        raise UnsupportedTransformer(f"widths {dim} / {adim} are not multiples of the head widths {head} / {ahead}")
    b0 = "transformer_blocks.0."
    text = shapes.get(b0 + "attn2.to_k.weight", (dim, dim))[1]
    atext = shapes.get(b0 + "audio_attn2.to_k.weight", (adim, adim))[1]
    mods = shapes.get(b0 + "scale_shift_table", (6, dim))[0]
    amods = shapes.get(b0 + "audio_scale_shift_table", (6, adim))[0]
    gated = (b0 + "attn1.to_gate_logits.weight") in shapes
    agated = (b0 + "audio_attn1.to_gate_logits.weight") in shapes
    max_pos = list(cfg.get("positional_embedding_max_pos") or [20, 2048, 2048])
    amax = list(cfg.get("audio_positional_embedding_max_pos") or [20])
    double = str(cfg.get("frequencies_precision", "float64")) == "float64"
    out = {
        "in_channels": int(cin), "out_channels": int(cout), "patch_size": 1, "patch_size_t": 1,
        "num_attention_heads": int(dim // head), "attention_head_dim": head, "cross_attention_dim": int(text),
        "vae_scale_factors": (8, 32, 32), "pos_embed_max_pos": int(max_pos[0]), "base_height": int(max_pos[1]), "base_width": int(max_pos[2]),
        "gated_attn": gated, "cross_attn_mod": mods == 9,
        "audio_in_channels": int(acin), "audio_out_channels": int(acout), "audio_patch_size": 1, "audio_patch_size_t": 1,
        "audio_num_attention_heads": int(adim // ahead), "audio_attention_head_dim": ahead, "audio_cross_attention_dim": int(atext),
        "audio_scale_factor": 4, "audio_pos_embed_max_pos": int(amax[0]), "audio_sampling_rate": 16000, "audio_hop_length": 160,
        "audio_gated_attn": agated, "audio_cross_attn_mod": amods == 9,
        "num_layers": len(blocks), "activation_fn": "gelu-approximate", "qk_norm": "rms_norm_across_heads",
        "norm_elementwise_affine": False, "norm_eps": float(cfg.get("norm_eps", 1e-6)), "caption_channels": int(cfg.get("caption_channels", 3840)),
        "attention_bias": (b0 + "attn1.to_q.bias") in shapes, "attention_out_bias": (b0 + "attn1.to_out.0.bias") in shapes,
        "rope_theta": float(cfg.get("positional_embedding_theta", 10000.0)), "rope_double_precision": double, "causal_offset": 1,
        "timestep_scale_multiplier": int(cfg.get("timestep_scale_multiplier", 1000)),
        "cross_attn_timestep_scale_multiplier": int(float(cfg.get("av_ca_timestep_scale_multiplier", 1000))),
        "rope_type": str(cfg.get("rope_type", "split")), "use_prompt_embeddings": "caption_projection.linear_1.weight" in shapes,
        "perturbed_attn": True, "ff_bias": (b0 + "ff.net.0.proj.bias") in shapes, "audio_ff_bias": (b0 + "audio_ff.net.0.proj.bias") in shapes,
        "use_prompt_adaln_single": "prompt_adaln_single.linear.weight" in shapes,
        "use_keyframes_abs_pos_embedding": "keyframes_abs_pos_embedding" in shapes,
    }
    connector: dict[str, Any] = {}
    for name, width, hd in (("video", dim, int(cfg.get("connector_attention_head_dim") or head)),
                            ("audio", adim, int(cfg.get("audio_connector_attention_head_dim") or ahead))):
        pre = f"{name}_embeddings_connector."
        layers = {int(k.split(".")[2]) for k in shapes if k.startswith(pre + "transformer_1d_blocks.")}
        if not layers:
            continue
        regs = shapes.get(pre + "learnable_registers")
        connector[name] = {"num_attention_heads": int(width // hd), "attention_head_dim": hd, "num_layers": len(layers),
                           "num_learnable_registers": int(regs[0]) if regs else None,
                           "rope_base_seq_len": int((cfg.get("connector_positional_embedding_max_pos") or [4096])[0]),
                           "rope_theta": out["rope_theta"], "rope_double_precision": double, "rope_type": out["rope_type"],
                           "gated_attention": (pre + "transformer_1d_blocks.0.attn1.to_gate_logits.weight") in shapes,
                           "causal_temporal_positioning": bool(cfg.get("causal_temporal_positioning", False))}
    return out, connector


def _version(config: dict[str, Any], connector: dict[str, Any], meta: dict[str, Any]) -> str:
    text = json.dumps({k: str(v)[:200] for k, v in meta.items()})
    m = re.search(r'"?(?:ltx_version|model_version)"?\s*[:=]\s*\\?"?(\d+\.\d+)', text)
    if m:
        return m.group(1)
    if config["use_keyframes_abs_pos_embedding"]:
        return "2.5"
    if connector and config["cross_attn_mod"]:
        return "2.3"
    return "2.0" if config["use_prompt_embeddings"] else "?"


_FORMATS = {"F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2", "BF16": "bfloat16", "F16": "float16", "F32": "float32"}


def inspect_transformer(path: str | Path) -> LtxFileInfo:
    """Header-only facts (config, storage, version); refuses anything that is not an LTX-2.x audio-video DiT."""
    tensors, meta = read_header(path)
    table = strip_prefixes(tensors, PREFIXES)
    shapes = {k: tuple(v.shape) for k, v in table.items()}
    config, connector = config_from(shapes, meta)
    if not connector and not config["use_prompt_embeddings"]:
        raise UnsupportedTransformer("this LTX-2.x file has neither text connectors nor caption projections")
    formats = Counter(_FORMATS.get(info.dtype, info.dtype) for info in table.values())
    weights = Counter(_FORMATS.get(info.dtype, info.dtype) for k, info in table.items() if len(info.shape) == 2 and k.endswith(".weight"))
    return LtxFileInfo(config, connector, weights.most_common(1)[0][0], dict(formats), _version(config, connector, meta), meta)



class LtxAttnProcessor:
    """diffusers' LTX-2 attention processors (`LTX2AudioVideoAttnProcessor` / `LTX2PerturbedAttnProcessor`) on the shared attention
    call site: q / k RMS norms across heads, split or interleaved RoPE with separate query and key frequencies (the
    audio-to-video and video-to-audio cross attentions), per-head sigmoid gates times 2, and the perturbed pass (values
    only) of spatio-temporal guidance."""

    def __call__(self, attn: Any, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor | None = None,
                 attention_mask: torch.Tensor | None = None, query_rotary_emb: Any = None, key_rotary_emb: Any = None,
                 perturbation_mask: torch.Tensor | None = None, all_perturbed: Any = None) -> torch.Tensor:
        from diffusers.models.transformers.transformer_ltx2 import apply_interleaved_rotary_emb, apply_split_rotary_emb

        context = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        gates = attn.to_gate_logits(hidden_states) if attn.to_gate_logits is not None else None
        value = attn.to_v(context)
        if all_perturbed is None:
            all_perturbed = bool(perturbation_mask is not None and torch.all(perturbation_mask == 0))
        if all_perturbed:
            out = value
        else:
            query = attn.norm_q(attn.to_q(hidden_states))
            key = attn.norm_k(attn.to_k(context))
            if query_rotary_emb is not None:
                rope = apply_split_rotary_emb if attn.rope_type == "split" else apply_interleaved_rotary_emb
                query = rope(query, query_rotary_emb)
                key = rope(key, key_rotary_emb if key_rotary_emb is not None else query_rotary_emb)
            b, sq, _ = query.shape
            mask = None
            if attention_mask is not None:
                mask = attention_mask.to(query.dtype)
                if mask.ndim == 3:
                    mask = mask.unsqueeze(1)
            out = attention(query.unflatten(2, (attn.heads, -1)), key.unflatten(2, (attn.heads, -1)), value.unflatten(2, (attn.heads, -1)),
                            mask=mask, layout="bshd").flatten(2, 3).to(query.dtype)
            if perturbation_mask is not None:
                out = torch.lerp(value, out, perturbation_mask.to(out.dtype))
        if gates is not None:
            out = (out.unflatten(2, (attn.heads, -1)) * (2.0 * torch.sigmoid(gates)).unsqueeze(-1)).flatten(2, 3)
        return attn.to_out[1](attn.to_out[0](out))


def _use_processor(module: nn.Module) -> None:
    from diffusers.models.transformers.transformer_ltx2 import LTX2Attention

    proc = LtxAttnProcessor()
    for m in module.modules():
        if isinstance(m, LTX2Attention):
            m.processor = proc


def build(config: dict[str, Any], connector: dict[str, Any]) -> nn.Module:
    """The network on the meta device: the diffusers transformer with the two connectors attached."""
    from diffusers import LTX2VideoTransformer3DModel
    from diffusers.models.condition_embedders.condition_embedder_ltx2 import LTX2ConnectorTransformer1d

    from graft_core.loading.meta import empty_module

    def make() -> nn.Module:
        net = LTX2VideoTransformer3DModel(**config)
        for name, kw in connector.items():
            setattr(net, f"{name}_connector", LTX2ConnectorTransformer1d(**kw))
        return net

    net = empty_module(make)
    _use_processor(net)
    return net


def convert(state: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in state.items():
        new = rename(key)
        if new is not None:
            out[new] = value
    return out


def load_transformer(path: str | Path, *, device: str | torch.device = "cpu", compute_dtype: torch.dtype = torch.bfloat16,
                     storage: torch.dtype | None = None) -> tuple[nn.Module, LtxFileInfo, QuantReport]:
    """Load the network keeping the file's storage format (`storage` re-types plain linear weights; GGUF blocks stay quantised).
    Modulation tables, norms and the registers stay float32, as the reference keeps them."""
    info = inspect_transformer(path)
    state = convert(strip_prefixes(open_state_dict(path), PREFIXES))
    model = build(info.config, info.connector)
    report = load_quantized(model, state, device=device, compute_dtype=compute_dtype, storage=storage)
    return model.eval().requires_grad_(False), info, report
