"""Image and video inputs of the VL encoders: transformers' own processors, built from the vendored configs of each
release (`configs/<family>/preprocessor_config.json`, `video_preprocessor_config.json`), with the runtime's vendored
tokenizer. The processor expands every `<|image_pad|>` / `<|video_pad|>` of the rendered text into the token count of
its picture (`grid_thw.prod() // merge_size**2`; Qwen3-VL videos also get a `<t seconds>` label per merged frame
pair) and gives the modality token types (0 text, 1 image, 2 video) the 3-axis rotary layout is computed from.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np

import graft_core.loading  # noqa: F401  (hub libraries offline)
from graft_core.configs import config_dir

# encoder family -> (vendored folder, transformers processor class)
FOLDERS = {"qwen3_vl": ("qwen3-vl", "Qwen3VLProcessor"), "qwen2_5_vl": ("qwen2.5-vl", "Qwen2_5_VLProcessor"),
           "qwen3_5": ("qwen3.5", "Qwen3VLProcessor"), "qwen4_moe": ("qwen3.5", "Qwen3VLProcessor")}  # Qwen4 takes Qwen3.5's
IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
VIDEO = "<|vision_start|><|video_pad|><|vision_end|>"
IMAGE_PAD, VIDEO_PAD = "<|image_pad|>", "<|video_pad|>"
VISION_KEYS = ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw", "second_per_grid_ts")


def has_vision(family: str) -> bool:
    return family in FOLDERS


@cache
def image_processor(family: str) -> Any:
    if family == "gemma4_unified":  # its class holds the values of the release
        from transformers.models.gemma4_unified.image_processing_gemma4_unified import Gemma4UnifiedImageProcessor

        return Gemma4UnifiedImageProcessor()
    from transformers import AutoImageProcessor

    return AutoImageProcessor.from_pretrained(str(config_dir(_folder(family))), local_files_only=True)


@cache
def video_processor(family: str) -> Any:
    from transformers import AutoVideoProcessor

    return AutoVideoProcessor.from_pretrained(str(config_dir(_folder(family))), local_files_only=True)


@cache
def processor(family: str) -> Any:
    """The release's processor (tokenizer + image + video processor) on the vendored files."""
    import transformers

    from graft_core.text.registry import FAMILIES
    from graft_core.text.tokenize import tokenizer

    cls = getattr(transformers, FOLDERS[family][1])
    return cls(image_processor=image_processor(family), tokenizer=tokenizer(FAMILIES[family].tokenizer),
               video_processor=video_processor(family))


def _folder(family: str) -> str:
    if family not in FOLDERS:
        raise ValueError(f"{family} encoders have no vision tower (VL families: {', '.join(FOLDERS)})")
    return FOLDERS[family][0]


def merge_size(family: str) -> int:
    return int(image_processor(family).merge_size)


def tokens_per_image(grid_thw: Any, merge: int = 2) -> int:
    """Pad tokens of one picture: its patch grid over the spatial merge."""
    t, h, w = (int(x) for x in grid_thw)
    return t * h * w // (merge * merge)


def to_pil(image: Any) -> Any:
    """A PIL picture from a Graft image value (`[H, W, C]` or `[1, H, W, C]` float 0..1 or uint8, C 1, 3 or 4), a numpy
    array or a PIL picture. Four channels give an RGBA picture (use `resize.on_white` where a recipe flattens alpha)."""
    from PIL import Image

    if isinstance(image, Image.Image):
        return image
    arr = image.detach().cpu().float().numpy() if hasattr(image, "detach") else np.asarray(image)
    if arr.ndim == 4:
        if arr.shape[0] != 1:
            raise ValueError(f"one picture per entry, got a batch of {arr.shape[0]} (pass the pictures as a list)")
        arr = arr[0]
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.ndim != 3 or arr.shape[-1] not in (1, 3, 4):
        raise ValueError(f"a picture is [H, W, C] with 1, 3 or 4 channels, got shape {tuple(arr.shape)}")
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr.astype(np.float64) * 255.0), 0, 255).astype(np.uint8)
    if arr.shape[-1] == 1:
        return Image.fromarray(arr[..., 0], "L").convert("RGB")
    return Image.fromarray(arr, "RGBA" if arr.shape[-1] == 4 else "RGB")


def to_frames(video: Any) -> np.ndarray:
    """`[T, H, W, 3]` uint8 frames from a Graft video / image batch (float 0..1 or uint8) or a list of pictures."""
    if isinstance(video, (list, tuple)):
        return np.stack([np.asarray(to_pil(f).convert("RGB")) for f in video])
    arr = video.detach().cpu().float().numpy() if hasattr(video, "detach") else np.asarray(video)
    if arr.ndim != 4 or arr.shape[-1] < 3:
        raise ValueError(f"a video is [T, H, W, C], got shape {tuple(arr.shape)}")
    arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr.astype(np.float64) * 255.0), 0, 255).astype(np.uint8)
    return arr


def _rgb(image: Any) -> Any:
    pic = to_pil(image)
    return pic if pic.mode == "RGB" else pic.convert("RGB")


def image_inputs(family: str, images: list[Any], **overrides: Any) -> dict[str, Any]:
    """`pixel_values` and `image_grid_thw` (Gemma 4: `image_position_ids`) of pictures (one processor call; `overrides` e.g. `min_pixels`)."""
    out = image_processor(family)(images=[_rgb(i) for i in images], return_tensors="pt", **overrides)
    return {k: out[k] for k in ("pixel_values", "image_grid_thw", "image_position_ids") if k in out}


def video_inputs(family: str, videos: list[Any], *, fps: float | list[float] | None = None, **overrides: Any) -> dict[str, Any]:
    """`pixel_values_videos` and `video_grid_thw` of already-sampled frame stacks (no frame sampling here)."""
    kwargs = dict(do_sample_frames=False, return_tensors="pt", **overrides)
    if fps is not None:
        kwargs["video_metadata"] = _metadata(videos, fps)
    out = video_processor(family)(videos=[to_frames(v) for v in videos], **kwargs)
    return {k: out[k] for k in ("pixel_values_videos", "video_grid_thw") if k in out}


def _metadata(videos: list[Any], fps: float | list[float]) -> list[dict]:
    rates = fps if isinstance(fps, (list, tuple)) else [fps] * len(videos)
    return [{"fps": float(r), "total_num_frames": len(to_frames(v)), "frames_indices": list(range(len(to_frames(v))))}
            for v, r in zip(videos, rates)]


def expand(family: str, text: str, images: list[Any] = (), videos: list[Any] = (), *, fps: Any = None,
           overrides: dict | None = None) -> tuple[list[int], list[int], dict[str, Any]]:
    """Token ids of `text` with each vision placeholder expanded for its picture or video (in order), the modality
    token types, and the vision tensors the encoder takes (`VISION_KEYS`)."""
    images, videos = list(images or ()), list(videos or ())
    n_img, n_vid = text.count(IMAGE_PAD), text.count(VIDEO_PAD)
    if n_img != len(images) or n_vid != len(videos):
        raise ValueError(f"the rendered prompt has {n_img} image and {n_vid} video placeholders for {len(images)} images and "
                         f"{len(videos)} videos")
    kwargs: dict[str, Any] = {"text": [text], "return_tensors": "pt"}
    if images:
        kwargs["images"] = [_rgb(i) for i in images]
    if videos:
        kwargs["videos"] = [to_frames(v) for v in videos]
        kwargs["do_sample_frames"] = False
        if fps is not None:
            kwargs["video_metadata"] = _metadata(videos, fps)
    kwargs.update(overrides or {})
    out = processor(family)(**kwargs)
    ids = [int(i) for i in out["input_ids"][0]]
    types = [int(t) for t in out["mm_token_type_ids"][0]] if "mm_token_type_ids" in out else token_types(family, ids)
    vision = {k: out[k] for k in VISION_KEYS if k in out}
    return ids, types, vision


def token_types(family: str, ids: list[int]) -> list[int]:
    """Modality token types of a token sequence (0 text, 1 image pad, 2 video pad)."""
    tok = processor(family).tokenizer
    image_id, video_id = tok.convert_tokens_to_ids(IMAGE_PAD), tok.convert_tokens_to_ids(VIDEO_PAD)
    return [1 if i == image_id else 2 if i == video_id else 0 for i in ids]


def concat(parts: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The vision tensors of several prompts run as one batch (pictures in prompt order)."""
    import torch

    parts = [p for p in parts if p]
    if not parts:
        return None
    return {k: torch.cat([p[k] for p in parts if k in p], dim=0) for k in VISION_KEYS if any(k in p for p in parts)}
