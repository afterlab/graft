"""Text runtime interface (docs/contracts/families.md, "Text encoders"): encoder, tap and recipe descriptions a family
writes once; the text runtime (`api.encode`) turns them into conditioning tensors."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class TapSpec:
    """Which hidden states become the embedding: layer indexes, whether the last one is taken before the final norm,
    and how several layers combine.

    Indexes follow transformers' `hidden_states` tuple of the full model: 0 is the embedding output, i the output of
    decoder layer i - 1, and the layer count the final norm's output (negative indexes count from the end, so -2 is
    the second-to-last layer's output). `prenorm_last` takes that last one before the norm. `combine`: `single` one
    tap `[B, L, D]`, `stack` `[B, K, L, D]`, `concat` `[B, L, K * D]` (taps in the order given)."""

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
    """The text a recipe feeds the tokenizer. `extras`: `prefix` (the text before the user's prompt, for
    `drop_prefix="system"`), `middle` (the text before which `padding="middle"` inserts pads) and `position_ids`
    (explicit 3-axis positions `[3, L]` for image tokens)."""

    text: str
    images: tuple[Any, ...] = ()
    videos: tuple[Any, ...] = ()
    extras: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Recipe:
    """How a family turns prompts into conditioning (graft_core.text.run.encode).

    `padding`: `none` (each prompt at its own length), `right` / `left` (to `max_length`, or the longest prompt of the
    call), `multiple_of:N` (right, to a multiple of N), `middle` (pads inserted before `extras["middle"]`).
    `positions`: `default` (0..L-1 per row), `cumulative_valid` (pads do not advance the position), `pad_is_1` (pads
    at position 1). Prompts are run as one batch only when that cannot change a result (`batched`, fixed-length
    padding and no linear-attention layers), else one at a time. `drop_prefix`: tokens removed from the front of
    every prompt (`system`: the rendered `prefix`). `post`: `masked_list` (one `[L_i, D]` tensor per prompt, pads
    removed), `trim_zero_pad` (`[B, L_max, D]` of the valid tokens, zero padded), `keep_pads` (`[B, L, D]` as encoded),
    `times_mask` (`keep_pads` with pads zeroed). `max_length`: tokens kept per prompt (truncation) and the fixed
    padding length. `outputs`: `embeds` and optionally `ids` and `taps` (every tap separately, in `extras`)."""

    id: str
    version: int
    render: Callable[[str, list[Any] | None, list[Any] | None], RenderedPrompt]  # (prompt, images, videos)
    taps: TapSpec
    padding: str = "none"  # none | right | left | multiple_of:N | middle
    positions: str = "default"  # default | cumulative_valid | pad_is_1
    batch_policy: Literal["batched", "per_prompt"] = "batched"
    drop_prefix: int | Literal["system"] = 0
    post: Literal["masked_list", "trim_zero_pad", "keep_pads", "times_mask"] = "masked_list"
    outputs: frozenset[str] = frozenset({"embeds"})
    max_length: int | None = None


@dataclass
class TextOutput:
    embeds: Any  # [B, L, D] or a list of [L_i, D] (masked_list)
    mask: Any = None  # [B, L] bool
    extras: dict = field(default_factory=dict)  # pooled, hidden states of other taps, token ids
