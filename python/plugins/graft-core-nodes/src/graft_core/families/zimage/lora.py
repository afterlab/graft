"""LoRA targets of Z-Image: the live network's own (original) module names, plus the names LoRA files use for them.

- PEFT / diffusers (the released distill patch, ai-toolkit, musubi): `[diffusion_model.]layers.N.attention.to_q|to_k|to_v` land in
  their rows of the fused `attention.qkv` (`targets.split_into_fused`), `attention.to_out.0` is `attention.out`, with or
  without the `base_model.model.` wrapper and `lora_A.default` names (the shared key reader strips those).
- kohya `lora_unet_layers_N_attention_to_q` / `..._to_out_0` / `..._qkv` / `..._feed_forward_w1`: the underscored forms of the same
  names (diffusers' `_convert_non_diffusers_z_image_lora_to_diffusers` reads the same keys).
The text encoder has no LoRA namespace (decoder-LLM towers are not mapped yet).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graft_core.loras import targets as t


def _shapes(base: Path) -> dict[str, tuple[int, ...]]:
    from graft_core.families.zimage.checkpoint import inspect
    from graft_core.families.zimage.network import ZImageDiT
    from graft_core.loading.meta import empty_module

    cfg = inspect(base).config
    return t._cached(("shapes", "zimage", cfg), lambda: t.weight_shapes(empty_module(lambda: ZImageDiT(cfg))))


def model_index(base: Path) -> t.ComponentIndex:
    def build() -> t.ComponentIndex:
        shapes = _shapes(base)
        index = t.direct_index("transformer", shapes)
        t.split_into_fused(index, "qkv", ("to_q", "to_k", "to_v"))
        for name in list(shapes):
            if name.endswith(".attention.out"):
                index.add((name[: -len(".out")] + ".to_out.0",), index.sources[name])
            if name == "x_embedder":
                index.add(("all_x_embedder.2-1",), index.sources[name])
            if name.startswith("final_layer."):
                index.add(("all_final_layer.2-1." + name[len("final_layer."):],), index.sources[name])
        return index

    return t._cached(t._model_key("zimage", base), build)


def lora(arch: str, base: Path | None) -> dict[str, Any]:
    return {} if base is None else {"model": model_index(base)}
