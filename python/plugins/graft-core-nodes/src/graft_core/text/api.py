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
from typing import TYPE_CHECKING, Any

import graft as g
import torch

from graft_core.text.registry import EncoderInfo, FAMILIES
from graft_core.text.registry import inspect as _inspect
from graft_core.text.spec import EncoderSpec, Recipe, TextOutput

if TYPE_CHECKING:
    from graft_core.text.vision.towers import ImageEncoder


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


def load_image_encoder(path: str | Path, *, device: str | torch.device = "cpu", dtype: torch.dtype | None = None) -> ImageEncoder:
    """The CLIP, SigLIP or SigLIP2 vision encoder of a file, on `device`. `dtype`: what it computes in (default: float32 on the CPU,
    the file's dtype on an accelerator)."""
    from graft_core.text.vision.towers import load_image_encoder as _load

    return _load(path, device=device, dtype=dtype)


def encode_images(encoder: ImageEncoder, images: list[Any], *, hidden_layer: int | None = None, **processor_kwargs: Any) -> dict[str, torch.Tensor]:
    """The features of pictures (tensors `[H, W, C]` in 0..1 or PIL images), in one forward: `last_hidden_state` `[N, T, D]`, and where
    the encoder has them `pooled`, `image_embeds` (CLIP's projection), `hidden` (`hidden_states[hidden_layer]`, when asked) and
    `spatial_shapes` (SigLIP2). Other keywords go to the release's image processor."""
    from graft_core.text.vision.towers import encode_images as _encode

    return _encode(encoder, images, hidden_layer=hidden_layer, **processor_kwargs)


def encode_with(ctx: g.Context, clip: g.ModelHandle, recipe: Recipe, prompts: list[str], *, images: list[Any] | None = None,
                videos: list[Any] | None = None) -> TextOutput:
    """Encode `prompts` with a `Clip` handle inside a node, for every text encoder `load_text_encoder` opens. The encoder runs
    where the handle's `device` asks (auto: the CPU when it does not fit the free accelerator memory), with the handle's
    patches applied; a prompt that was encoded before comes from the cache without loading it.

    `images` / `videos`: one entry per prompt (a picture, a list of pictures or None), for a VL encoder; the others raise
    a `NotImplementedError`."""
    from graft_core.loading.memory import encoder_device
    from graft_core.loras.engine import use_model
    from graft_core.text import encoders
    from graft_core.text.cache import cached_encode

    def run() -> TextOutput:
        slot = clip.descriptor.get("slot", "text")
        with use_model(ctx, clip, device=encoder_device(ctx, clip.descriptor)) as entry:
            module = getattr(entry.module, slot)
            if isinstance(module, encoders.Encoder):
                if encoders.given(videos):
                    raise NotReady(f"{module.info.title} takes no video inputs here")
                return encoders.encode(module, recipe, prompts, images)
            return encode(module, recipe, prompts, images, videos)

    return cached_encode(ctx, clip, recipe, prompts, images, videos, run)  # a hit never asks the manager for the encoder
