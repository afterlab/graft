"""LoRA targets of Qwen-Image: the network's own (diffusers) module names. Files name them bare
(`transformer_blocks.0.attn.add_k_proj`, the Lightning LoRAs), with a `diffusion_model.` / `model.diffusion_model.` /
`transformer.` prefix or PEFT's wrapper (stripped by the key parser), or underscored after `lora_unet_` /
`lora_transformer_` (kohya). No text-encoder targets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graft_core.loras import targets as t


def _shapes(base: Path) -> dict[str, tuple[int, ...]]:
    from graft_core.families.qwen_image.inspect import inspect
    from graft_core.families.qwen_image.network import QwenImageTransformer
    from graft_core.loading.meta import empty_module

    cfg = inspect(base).config
    return t._cached(("shapes", "qwen_image", cfg), lambda: t.weight_shapes(empty_module(lambda: QwenImageTransformer(cfg))))


def model_index(base: Path) -> t.ComponentIndex:
    return t._cached(t._model_key("qwen_image", base), lambda: t.direct_index("transformer", _shapes(base)))


def lora(arch: str, base: Path | None) -> dict[str, Any]:
    return {} if base is None else {"model": model_index(base)}
