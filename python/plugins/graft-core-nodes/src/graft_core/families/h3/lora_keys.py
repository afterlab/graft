"""LoRA targets of MiniMax H3 (video with sound): the network's own (release) module names, plus the names LoRA files use
for them (the H3-Image vocabulary: ai-toolkit / ComfyUI `diffusion_model.`, bare, musubi-tuner, DiffSynth-Studio and
diffusers names through `graft_core.loras.vocab` "minimax_h3"), over the video transformer's shapes (audio projections
included). No text-encoder targets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graft_core.loras import targets as t
from graft_core.loras import vocab


def _shapes(base: Path) -> dict[str, tuple[int, ...]]:
    from graft_core.families.h3.inspect import inspect
    from graft_core.families.minimax_dit.network import MiniMaxDiT
    from graft_core.loading.meta import empty_module

    cfg = inspect(base).config
    return t._cached(("shapes", "h3", cfg), lambda: t.weight_shapes(empty_module(lambda: MiniMaxDiT(cfg))))


def model_index(base: Path) -> t.ComponentIndex:
    return t._cached(t._model_key("h3", base), lambda: vocab.vocab_index("transformer", _shapes(base), vocab.VOCABS["minimax_h3"], live="reference"))


def lora(arch: str, base: Path | None) -> dict[str, Any]:
    return {} if base is None else {"model": model_index(base)}
