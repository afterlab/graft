"""LoRA targets of Ideogram 4.6: the network's own module names (the single-file ones: `layers.N.attention.qkv`,
`attention.o`, `feed_forward.w1 / w2 / w3`, `adaln_modulation`, ...), with the `diffusion_model.` prefix of ComfyUI and
ai-toolkit files or the `transformer.` one of diffusers / PEFT files, which the key parser strips. diffusers' split names
land where the single file holds them: `attention.to_q / to_k / to_v` in their thirds of `attention.qkv` (q rows first)
and `attention.to_out.0` on `attention.o`. No text-encoder targets (the magic prompt LoRA has its own node)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graft_core.loras import targets as t


def _shapes(base: Path) -> dict[str, tuple[int, ...]]:
    from graft_core.families.ideogram46.inspect import inspect
    from graft_core.families.ideogram46.network import Ideogram46Transformer
    from graft_core.loading.meta import empty_module

    cfg = inspect(base).config
    return t._cached(("shapes", "ideogram46", cfg), lambda: t.weight_shapes(empty_module(lambda: Ideogram46Transformer(cfg))))


def _index(base: Path) -> t.ComponentIndex:
    index = t.direct_index("transformer", _shapes(base))
    t.split_into_fused(index, "attention.qkv", ("attention.to_q", "attention.to_k", "attention.to_v"))
    for name, source in list(index.sources.items()):
        if name.endswith(".attention.o") and source.targets[0].module == name:
            index.add((name[: -len(".o")] + ".to_out.0",), source)
    return index


def model_index(base: Path) -> t.ComponentIndex:
    return t.cached_index("ideogram46", base, lambda: _index(base))


def lora(arch: str, base: Path | None) -> dict[str, Any]:
    return {} if base is None else {"model": model_index(base)}
