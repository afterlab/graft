"""LoRA targets of Qwen-Image 2.1: the network's own module names (the single-file names, fused `img_mlp.gate_up`),
with any of the `diffusion_model.` / `model.diffusion_model.` / `transformer.` prefixes the key parser strips. LoRA,
LyCORIS and full-diff adapters (the published Turbo LoRA carries `.diff` tensors on the norms) all land on these
names. Diffusers-named adapters of the split SwiGLU (`img_mlp.gate_layer` / `img_mlp.proj`) do not map: the LoRA
engine places a file module onto whole target rows only. No text-encoder targets."""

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


def model_index(base: Path) -> t.ComponentIndex:
    return t._cached(t._model_key("qwen_image21", base), lambda: t.direct_index("transformer", _shapes(base)))


def lora(arch: str, base: Path | None) -> dict[str, Any]:
    return {} if base is None else {"model": model_index(base)}
