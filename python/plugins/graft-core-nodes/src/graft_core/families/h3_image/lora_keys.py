"""LoRA targets of MiniMax H3-Image: the network's own (release) module names, plus the names LoRA files use for them.

ai-toolkit (`diffusion_model.`), bare reference-named files, musubi-tuner (`lora_unet_blocks_0_attn_qkv_proj`, flattened) and
DiffSynth-Studio (peft `.default.` names over the checkpoint's per-head interleaved `qkv_proj` rows) land on these names;
diffusers-named files (`transformer_blocks.N.attn.to_q`, `ff.net.0.proj` as `[value; gate]`, `proj_out`) map through the
MiniMax-H3 vocabulary's row maps (`graft_core.loras.vocab`). No text-encoder targets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graft_core.loras import targets as t
from graft_core.loras import vocab


def _shapes(base: Path) -> dict[str, tuple[int, ...]]:
    from graft_core.families.h3_image.inspect import inspect
    from graft_core.families.minimax_dit.network import MiniMaxDiT
    from graft_core.loading.meta import empty_module

    cfg = inspect(base).config
    return t._cached(("shapes", "h3_image", cfg), lambda: t.weight_shapes(empty_module(lambda: MiniMaxDiT(cfg))))


def model_index(base: Path) -> t.ComponentIndex:
    return t._cached(t._model_key("h3_image", base),
                     lambda: vocab.vocab_index("transformer", _shapes(base), vocab.VOCABS["minimax_h3"], live="reference"))


def lora(arch: str, base: Path | None) -> dict[str, Any]:
    return {} if base is None else {"model": model_index(base)}
