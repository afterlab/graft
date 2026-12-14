"""Text runtime interface (docs/contracts/families.md, "Text encoders"): encoder, tap and recipe descriptions a family
writes once; the text runtime (`api.encode`) turns them into conditioning tensors."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class TapSpec:
    """Which hidden states become the embedding: layer indexes, whether the last one is taken before the final norm,
    and how several layers combine."""

    layers: tuple[int, ...]
    prenorm_last: bool = False
    combine: Literal["stack", "concat", "single"] = "single"


@dataclass(frozen=True)
class EncoderSpec:
    id: str
    hf_class: str  # transformers class name built from the vendored config
    config_dir: str  # vendored config folder (configs/<id>)
    layers: int
    hidden: int
    vocab: int
    tokenizer: str  # vendored tokenizer folder
    vision_class: str | None = None
    max_tap: int | None = None  # deepest layer any recipe taps (layers past it are not built)
    layout_detectors: tuple[Callable[[dict], bool], ...] = ()  # header -> True when the file is this encoder


@dataclass(frozen=True)
class RenderedPrompt:
    text: str
    images: tuple[Any, ...] = ()
    videos: tuple[Any, ...] = ()
    extras: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Recipe:
    id: str
    version: int
    render: Callable[..., RenderedPrompt]  # (prompt, images, videos) -> RenderedPrompt
    taps: TapSpec
    padding: str = "none"  # none | right | left | multiple_of:N | middle
    positions: str = "default"  # default | cumulative_valid | pad_is_1
    batch_policy: Literal["batched", "per_prompt"] = "batched"
    drop_prefix: int | Literal["system"] = 0
    post: Literal["masked_list", "trim_zero_pad", "keep_pads", "times_mask"] = "masked_list"
    outputs: frozenset[str] = frozenset({"embeds"})


@dataclass
class TextOutput:
    embeds: Any  # [B, L, D] or a list of [L_i, D] (masked_list)
    mask: Any = None  # [B, L] bool
    extras: dict = field(default_factory=dict)  # pooled, hidden states of other taps, token ids
