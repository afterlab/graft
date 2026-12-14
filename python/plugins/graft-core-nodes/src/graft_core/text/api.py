"""Text runtime entry points (docs/contracts/families.md, "Text encoders"). The API is frozen since T1: later changes
are additions only (seam SM9).

- `load(spec, path)` builds a decoder-LLM encoder from a single file (`spec.max_tap` truncates the decoder);
- `encode(module, recipe, prompts)` turns prompts into a `TextOutput`;
- `encode_with(ctx, clip, recipe, prompts)` does the same for a `Clip` handle from LoadTextEncoder inside a node (device
  choice, the model manager, LoRA patches);
- `inspect(path)` reads what a file is without loading it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graft_core.text.registry import EncoderInfo, FAMILIES
from graft_core.text.registry import inspect as _inspect
from graft_core.text.spec import EncoderSpec, Recipe, TextOutput


class NotReady(NotImplementedError):
    """A text runtime part that has not landed (vision towers: T2)."""


def inspect(path: str | Path, *, prefer: str | None = None) -> EncoderInfo:
    return _inspect(path, prefer=prefer)


def load(spec: EncoderSpec, path: Any, *, device: Any = "cpu", storage: Any = None) -> Any:
    """Build the encoder of `path` as `spec` describes it (`spec.id`: encoder family; `spec.max_tap`: deepest 0-based layer
    a recipe taps, so `max_tap + 1` layers are built). `storage`: a torch dtype the plain linear weights are re-stored in
    (None keeps the file's)."""
    from graft_core.text.load import build

    if spec.id not in FAMILIES:
        raise ValueError(f"no decoder-LLM encoder family {spec.id!r} (known: {', '.join(FAMILIES)})")
    info = _inspect(path, prefer=spec.id)
    if info.family != spec.id:
        raise ValueError(f"{Path(path).name} is a {FAMILIES[info.family].title} encoder, not {FAMILIES[spec.id].title}")
    layers = None if spec.max_tap is None else spec.max_tap + 1
    return build(info, path, layers=layers, device=device, storage=storage)


def encode(module: Any, recipe: Recipe, prompts: list[str], images: list[Any] | None = None) -> TextOutput:
    from graft_core.text.run import encode as _encode

    if images is not None and any(images):
        raise NotReady("image inputs of VLM encoders land with the vision towers (T2)")
    return _encode(module, recipe, prompts, images)


def encode_with(ctx: Any, clip: Any, recipe: Recipe, prompts: list[str], images: list[Any] | None = None) -> TextOutput:
    """`encode` through the model manager for a LoadTextEncoder handle: the encoder runs where the handle's `device`
    asks (auto: the CPU when it does not fit the free accelerator memory), with the handle's patches applied."""
    from graft_core.loading.memory import encoder_device
    from graft_core.loras.engine import use_model

    slot = clip.descriptor.get("slot", "text")
    with use_model(ctx, clip, device=encoder_device(ctx, clip.descriptor)) as entry:
        return encode(getattr(entry.module, slot), recipe, prompts, images)
