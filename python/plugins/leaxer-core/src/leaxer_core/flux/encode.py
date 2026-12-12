"""FLUX text encoding for the TextEncodeFlux node: the resolved T5 length, a small cache of encodings and the
two towers run through the patched-model path (LoRA text-encoder adapters apply)."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import leaxer as lx
import torch

from leaxer_core.flux.text import T5_LENGTHS, clip_pooled, t5_hidden
from leaxer_core.loading.memory import encoder_device
from leaxer_core.loras.engine import use_model

LENGTHS = {"256": 256, "512": 512}
CACHE_SIZE = 16
_cache: OrderedDict[tuple, tuple[torch.Tensor, torch.Tensor, int, int]] = OrderedDict()


@dataclass
class Encoded:
    t5: torch.Tensor  # [1, max_length, 4096] float32, CPU
    pooled: torch.Tensor  # [1, 768] float32, CPU
    max_length: int
    tokens: int
    cached: bool
    device: str


def resolve_length(choice: str) -> tuple[int, str]:
    """`(length, how)`. The compiler replaces `auto` by the variant's length (512 dev, 256 schnell) from the
    sampler the conditioning reaches; an `auto` that arrives unresolved means the variant is unknown here: 512."""
    if choice in LENGTHS:
        return LENGTHS[choice], "set"
    if choice == "auto":
        return T5_LENGTHS["dev"], "auto, unresolved: dev length"
    raise lx.UserError(f"max_length must be auto, 256 or 512, got {choice!r}")


def encode(ctx: lx.Context, clip: lx.ModelHandle, clip_text: str, t5_text: str, length: int) -> Encoded:
    key = (clip.descriptor.get("patched_key", clip.key), clip_text, t5_text, length)
    hit = _cache.get(key)
    if hit is not None:
        _cache.move_to_end(key)
        return Encoded(*hit, cached=True, device="-")
    device = encoder_device(ctx, clip.descriptor)
    with use_model(ctx, clip, device=device) as entry:
        towers = entry.module
        placed = str(next(towers.t5.parameters()).device) if device is None else "cpu"
        hidden, used = t5_hidden(towers.t5, t5_text, length)
        pooled = clip_pooled(towers.clip_l, clip_text)
    _cache[key] = (hidden, pooled, length, used)
    while len(_cache) > CACHE_SIZE:
        _cache.popitem(last=False)
    return Encoded(hidden, pooled, length, used, cached=False, device=placed)
