"""LoRA targets of SenseNova U1.6: the network's own module names, as the release's Python adapters name them
(`language_model.model.layers.N.self_attn.q_proj_mot_gen`, `mlp_mot_gen.gate_proj`, ...), and the ComfyUI names of the same
adapters (`diffusion_model.layers.N.self_attn.q_proj`, `layers.N.mlp.gate_proj`; the parser takes the `diffusion_model.`
prefix off), which name the generation weights without the suffix: the release's ComfyUI and Python step LoRAs hold the
same tensors under those two names (checked on the 8-step and 4-step files). The understanding weights keep their own
names (`language_model.model.layers.N.self_attn.q_proj`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graft_core.loras import targets as t

_GEN = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
_LAYERS = "language_model.model.layers."


def _shapes(base: Path) -> dict[str, tuple[int, ...]]:
    from graft_core.families.sensenova_u16.loaders import inspect
    from graft_core.families.sensenova_u16.network import SenseNovaU16
    from graft_core.loading.meta import empty_module

    cfg = inspect(base).config
    return t._cached(("shapes", "sensenova_u16", cfg), lambda: t.weight_shapes(empty_module(lambda: SenseNovaU16(cfg))))


def comfy_name(name: str) -> str | None:
    """The ComfyUI name of a generation linear (`language_model.model.layers.3.self_attn.q_proj_mot_gen` ->
    `layers.3.self_attn.q_proj`), or None."""
    if not name.startswith(_LAYERS) or not name.endswith("_mot_gen") and ".mlp_mot_gen." not in name:
        return None
    rest = name[len(_LAYERS):]
    n, _, tail = rest.partition(".")
    plain = tail.replace("mlp_mot_gen.", "mlp.").removesuffix("_mot_gen")
    return f"layers.{n}.{plain}" if plain in _GEN else None


def index_for(shapes: dict[str, tuple[int, ...]]) -> t.ComponentIndex:
    index = t.direct_index("transformer", shapes)
    for name, source in list(index.sources.items()):
        alias = comfy_name(name)
        if alias is not None and source.targets[0].module == name:
            index.add((alias,), source)
    return index


def model_index(base: Path) -> t.ComponentIndex:
    return t.cached_index("sensenova_u16", base, lambda: index_for(_shapes(base)))


def lora(arch: str, base: Path | None) -> dict[str, Any]:
    return {} if base is None else {"model": model_index(base)}
