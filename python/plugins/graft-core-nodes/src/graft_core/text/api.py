"""Text runtime entry points (docs/contracts/families.md, "Text encoders"). The API is frozen since T1: later changes
are additions only (seam SM9).

- `load(spec, path)` builds a decoder-LLM encoder from a single file (`spec.max_tap` truncates the decoder);
- `encode(module, recipe, prompts)` turns prompts into a `TextOutput`;
- `encode_with(ctx, clip, recipe, prompts)` does the same for a `Clip` handle from LoadTextEncoder inside a node (device
  choice, the model manager, LoRA patches);
- `inspect(path)` reads what a file is without loading it;
- `encode_ids(module, ids, taps, vision=)` runs an already tokenized sequence (presentations built token by token);
- `vision_inputs(family, images=, videos=)` the processor tensors of pictures / videos, `tokens_per_image`;
- `load_image_encoder(path)` / `encode_images(encoder, images)`: CLIP ViT, SigLIP and SigLIP2 image encoders.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graft_core.text.registry import EncoderInfo, FAMILIES
from graft_core.text.registry import inspect as _inspect
from graft_core.text.spec import EncoderSpec, Recipe, TextOutput


class NotReady(NotImplementedError):
    """A text runtime part that has not landed."""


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


def encode(module: Any, recipe: Recipe, prompts: list[str], images: list[Any] | None = None, videos: list[Any] | None = None) -> TextOutput:
    """`images` / `videos`: one entry per prompt (a picture, a list of pictures or None); a VL encoder attaches its
    vision tower on the first picture."""
    from graft_core.text.run import encode as _encode

    return _encode(module, recipe, prompts, images, videos)


def encode_ids(module: Any, ids: list[int], taps: Any, *, vision: dict | None = None, types: list[int] | None = None) -> TextOutput:
    from graft_core.text.run import encode_ids as _encode_ids

    return _encode_ids(module, ids, taps, vision=vision, types=types)


def vision_inputs(family: str, *, images: list[Any] | None = None, videos: list[Any] | None = None, fps: Any = None,
                  **overrides: Any) -> dict[str, Any]:
    """The processor tensors (`pixel_values`, `image_grid_thw`, `pixel_values_videos`, `video_grid_thw`) of pictures
    and of already-sampled videos for a VL encoder family."""
    from graft_core.text.vision import processing

    out: dict[str, Any] = {}
    if images:
        out.update(processing.image_inputs(family, images, **overrides))
    if videos:
        out.update(processing.video_inputs(family, videos, fps=fps, **overrides))
    return out


def tokens_per_image(family: str, grid_thw: Any) -> int:
    from graft_core.text.vision import processing

    return processing.tokens_per_image(grid_thw, processing.merge_size(family))


def load_image_encoder(path: Any, *, device: Any = "cpu", dtype: Any = None) -> Any:
    from graft_core.text.vision.towers import load_image_encoder as _load

    return _load(path, device=device, dtype=dtype)


def encode_images(encoder: Any, images: list[Any], *, hidden_layer: int | None = None, **processor_kwargs: Any) -> dict[str, Any]:
    from graft_core.text.vision.towers import encode_images as _encode

    return _encode(encoder, images, hidden_layer=hidden_layer, **processor_kwargs)


def encode_with(ctx: Any, clip: Any, recipe: Recipe, prompts: list[str], images: list[Any] | None = None,
                videos: list[Any] | None = None) -> TextOutput:
    """`encode` through the model manager for a LoadTextEncoder handle: the encoder runs where the handle's `device`
    asks (auto: the CPU when it does not fit the free accelerator memory), with the handle's patches applied."""
    from graft_core.loading.memory import encoder_device
    from graft_core.loras.engine import use_model
    from graft_core.text.cache import cached_encode

    def run() -> TextOutput:
        slot = clip.descriptor.get("slot", "text")
        with use_model(ctx, clip, device=encoder_device(ctx, clip.descriptor)) as entry:
            return encode(getattr(entry.module, slot), recipe, prompts, images, videos)

    return cached_encode(ctx, clip, recipe, prompts, images, videos, run)  # a hit never asks the manager for the encoder
