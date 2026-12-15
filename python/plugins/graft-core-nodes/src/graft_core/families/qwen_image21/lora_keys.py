"""LoRA targets of Qwen-Image 2.1: the network's own module names (the single-file names, fused `img_mlp.gate_up`),
with any of the `diffusion_model.` / `model.diffusion_model.` / `transformer.` prefixes the key parser strips, dotted
or underscored (kohya `lora_unet_transformer_blocks_0_attn_to_q`). LoRA (any rank per module: dynamic-rank files such
as the published Turbo LoRA), LyCORIS and full-diff adapters (the Turbo LoRA carries `.diff` tensors on the norms) all
land on these names. diffusers-named adapters of the split SwiGLU (`img_mlp.gate_layer` / `img_mlp.proj`, as PEFT
step LoRAs name them) land in their halves of `gate_up` (gate rows first). No text-encoder targets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graft_core.loras import targets as t


def _shapes(base: Path) -> dict[str, tuple[int, ...]]:
    from graft_core.families.qwen_image21.inspect import inspect
    from graft_core.families.qwen_image21.network import QwenImage21Transformer
    from graft_core.loading.meta import empty_module

    cfg = inspect(base).config
    return t._cached(("shapes", "qwen_image21", cfg), lambda: t.weight_shapes(empty_module(lambda: QwenImage21Transformer(cfg))))


def _index(base: Path) -> t.ComponentIndex:
    index = t.direct_index("transformer", _shapes(base))
    t.split_into_fused(index, "img_mlp.gate_up", ("img_mlp.gate_layer", "img_mlp.proj"))
    return index


def model_index(base: Path) -> t.ComponentIndex:
    return t._cached(t._model_key("qwen_image21", base), lambda: _index(base))


def lora(arch: str, base: Path | None) -> dict[str, Any]:
    return {} if base is None else {"model": model_index(base)}
