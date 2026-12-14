"""LoRA targets of Anima: the DiT and its LLM adapter under their own (original) names, which is what diffusion-pipe /
kohya-style files name (`diffusion_model.blocks.0.self_attn.q_proj.lora_A.weight`, `lora_unet_blocks_0_self_attn_q_proj`,
`diffusion_model.llm_adapter.blocks.0.cross_attn.q_proj`), plus diffusers' transformer names (`transformer.transformer_blocks.0.attn1.to_q`,
the renames of diffusers' Anima LoRA converter) as aliases. The index is built from the base file's own shapes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graft_core.loras import targets as t

COMPONENT = "transformer"
# original -> diffusers name parts (diffusers' _convert_non_diffusers_anima_lora_to_diffusers, read in reverse)
_DIFFUSERS = (
    ("blocks.", "transformer_blocks."),
    ("adaln_modulation_self_attn.1", "norm1.linear_1"), ("adaln_modulation_self_attn.2", "norm1.linear_2"),
    ("adaln_modulation_cross_attn.1", "norm2.linear_1"), ("adaln_modulation_cross_attn.2", "norm2.linear_2"),
    ("adaln_modulation_mlp.1", "norm3.linear_1"), ("adaln_modulation_mlp.2", "norm3.linear_2"),
    ("self_attn.q_proj", "attn1.to_q"), ("self_attn.k_proj", "attn1.to_k"), ("self_attn.v_proj", "attn1.to_v"),
    ("self_attn.output_proj", "attn1.to_out.0"),
    ("cross_attn.q_proj", "attn2.to_q"), ("cross_attn.k_proj", "attn2.to_k"), ("cross_attn.v_proj", "attn2.to_v"),
    ("cross_attn.output_proj", "attn2.to_out.0"),
    ("mlp.layer1", "ff.net.0.proj"), ("mlp.layer2", "ff.net.2"),
    ("final_layer.adaln_modulation.1", "norm_out.linear_1"), ("final_layer.adaln_modulation.2", "norm_out.linear_2"),
    ("final_layer.linear", "proj_out"), ("t_embedder.1", "time_embed.t_embedder"), ("x_embedder.proj.1", "patch_embed.proj"),
)


def diffusers_name(name: str) -> str | None:
    """diffusers' name of a DiT module (None for the LLM adapter, which diffusers keeps apart as text_conditioner)."""
    if name.startswith("llm_adapter."):
        return None
    out = name
    for old, new in _DIFFUSERS:
        out = out.replace(old, new)
    return out if out != name else None


def _shapes(base: Path) -> dict[str, tuple[int, ...]]:
    from graft_core.families.anima.inspect import inspect_file
    from graft_core.families.anima.network import AnimaDiT
    from graft_core.loading.meta import empty_module

    cfg = inspect_file(base).config
    return t._cached(("shapes", "anima", cfg), lambda: t.weight_shapes(empty_module(lambda: AnimaDiT(cfg))))


def model_index(base: Path) -> t.ComponentIndex:
    def build() -> t.ComponentIndex:
        index = t.direct_index(COMPONENT, _shapes(base))
        for name, source in list(index.sources.items()):
            alias = diffusers_name(name) if "." in name else None
            if alias:
                index.add((alias,), source)
        return index

    return t._cached(t._model_key("anima", base), build)


def lora(arch: str, base: Path | None) -> dict[str, Any]:
    return {} if base is None else {"model": model_index(base)}
