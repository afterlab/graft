"""LoRA targets of Wan: the network's own (release) module names. Files name them bare or with a `diffusion_model.` /
`model.diffusion_model.` prefix (ComfyUI, musubi-tuner, the lightx2v step-distillation LoRAs, with `.diff` / `.diff_b`
tensors for norms and biases), underscored after `lora_unet_` (kohya), or in diffusers' names (`transformer.blocks.0.attn1.to_q`,
PEFT `lora_A` / `lora_B`): the diffusers names map through the table below (diffusers 0.43
`single_file_utils.convert_wan_transformer_to_diffusers`, Apache-2.0, read as module names). No text-encoder targets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graft_core.loras import targets as t
from graft_core.loras.vocab import Same, Vocab, vocab_index

VOCAB = Vocab(same=(
    Same("blocks.{n}.self_attn.{x:q|k|v}", "blocks.{n}.attn1.to_{x}"),
    Same("blocks.{n}.self_attn.o", "blocks.{n}.attn1.to_out.0"),
    Same("blocks.{n}.cross_attn.{x:q|k|v}", "blocks.{n}.attn2.to_{x}"),
    Same("blocks.{n}.cross_attn.o", "blocks.{n}.attn2.to_out.0"),
    Same("blocks.{n}.cross_attn.k_img", "blocks.{n}.attn2.add_k_proj"),
    Same("blocks.{n}.cross_attn.v_img", "blocks.{n}.attn2.add_v_proj"),
    Same("blocks.{n}.ffn.0", "blocks.{n}.ffn.net.0.proj"),
    Same("blocks.{n}.ffn.2", "blocks.{n}.ffn.net.2"),
    Same("text_embedding.0", "condition_embedder.text_embedder.linear_1"),
    Same("text_embedding.2", "condition_embedder.text_embedder.linear_2"),
    Same("time_embedding.0", "condition_embedder.time_embedder.linear_1"),
    Same("time_embedding.2", "condition_embedder.time_embedder.linear_2"),
    Same("time_projection.1", "condition_embedder.time_proj"),
    Same("head.head", "proj_out"),
    Same("img_emb.proj.1", "condition_embedder.image_embedder.ff.net.0.proj"),
    Same("img_emb.proj.3", "condition_embedder.image_embedder.ff.net.2"),
), notes="Wan: reference names live; diffusers WanTransformer3DModel names mapped")


def _shapes(base: Path) -> dict[str, tuple[int, ...]]:
    from graft_core.families.wan.inspect import inspect
    from graft_core.families.wan.network import WanModel
    from graft_core.loading.meta import empty_module

    cfg = inspect(base).config
    return t._cached(("shapes", "wan", cfg), lambda: t.weight_shapes(empty_module(lambda: WanModel(cfg))))


def model_index(base: Path) -> t.ComponentIndex:
    return t._cached(t._model_key("wan", base), lambda: vocab_index("transformer", _shapes(base), VOCAB, live="reference"))


def lora(arch: str, base: Path | None) -> dict[str, Any]:
    return {} if base is None else {"model": model_index(base)}
