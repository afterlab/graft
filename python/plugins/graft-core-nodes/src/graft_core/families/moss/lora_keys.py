"""LoRA targets of MOSS-Image: the live network's own (Comfy-Org) module names, plus the split q/k/v names the vendor's
layout and most trainers write (`layers.N.proj.q` / `.k` / `.v`), which land in their rows of the fused `proj.qkv`
(`targets.split_into_fused`). Covers the Kromoss DMD LoRAs (`diffusion_model.layers.N.proj.q.lora_down.weight` + alpha),
the MOSS edit LoRA (`layers.N.proj.q.lora_A`, adapter_config `moss-edit-lora`), PEFT / ai-toolkit names on the fused
layout and kohya `lora_unet_layers_N_proj_qkv`. The index is built from the base file's own shapes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graft_core.loras import targets as t

COMPONENT = "transformer"


def _shapes(base: Path) -> dict[str, tuple[int, ...]]:
    from graft_core.families.moss.inspect import inspect_file
    from graft_core.families.moss.network import MossDiT
    from graft_core.loading.meta import empty_module

    cfg = inspect_file(base).config
    return t._cached(("shapes", "moss", cfg), lambda: t.weight_shapes(empty_module(lambda: MossDiT(cfg))))


def model_index(base: Path) -> t.ComponentIndex:
    def build() -> t.ComponentIndex:
        index = t.direct_index(COMPONENT, _shapes(base))
        t.split_into_fused(index, "qkv", ("q", "k", "v"))
        return index

    return t._cached(t._model_key("moss", base), build)


def lora(arch: str, base: Path | None) -> dict[str, Any]:
    return {} if base is None else {"model": model_index(base)}
