"""LoRA targets of Krea 2: the network's own (original krea-ai) module names, with the `diffusion_model.` prefix of the
reference trainer and ComfyUI files or the `base_model.model.` wrapper of ai-toolkit, which the key parser strips.
LoRA, LyCORIS and full-diff adapters (the published Turbo LoRA carries `diff_b` bias deltas on `first`, `tmlp`, `tproj`,
`txtmlp` and `last.linear`) land on these names. diffusers-named adapters (`transformer_blocks.N.attn.to_q`) do not map.
No text-encoder targets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graft_core.loras import targets as t


def _shapes(base: Path) -> dict[str, tuple[int, ...]]:
    from graft_core.families.krea2.inspect import inspect
    from graft_core.families.krea2.network import Krea2Transformer
    from graft_core.loading.meta import empty_module

    cfg = inspect(base).config
    return t._cached(("shapes", "krea2", cfg), lambda: t.weight_shapes(empty_module(lambda: Krea2Transformer(cfg))))


def model_index(base: Path) -> t.ComponentIndex:
    return t._cached(t._model_key("krea2", base), lambda: t.direct_index("transformer", _shapes(base)))


def lora(arch: str, base: Path | None) -> dict[str, Any]:
    return {} if base is None else {"model": model_index(base)}
