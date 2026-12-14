"""Value classes nodes receive and return. Tensors use torch when the worker provides it; the SDK
itself imports nothing heavy. Layouts: Image [B,H,W,C] float32 0..1 (straight RGB; transparency is an Image plus a
Mask, 1 = opaque), Mask [B,H,W], Latent N-D in model space (VAE scale/shift already applied; VAE nodes own the
conversion): [B,C,h,w] image, [B,C,T,h,w] video, [B,C,L] or [B,C,L,F] audio, joint latents as named `parts`.
Audio [B,C,S] float32 -1..1 at `sample_rate`; Video frames [F,H,W,C] float32 0..1 at `fps`, with optional audio
and an optional lazy `source` (a file and a frame range read on demand).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


@dataclass
class ImageValue:
    tensor: "torch.Tensor"


@dataclass
class MaskValue:
    tensor: "torch.Tensor"


@dataclass
class LatentValue:
    samples: "torch.Tensor"
    arch: str
    noise_mask: "torch.Tensor | None" = None
    batch_index: list[int] | None = None
    # A joint latent (audio + video): one tensor per part ("video", "audio"); `samples` is then the main part.
    parts: "dict[str, torch.Tensor] | None" = None
    # Per-part noise masks of a joint latent (1 = repaint), shaped as `noise_mask` for that part; a part not named has none.
    part_masks: "dict[str, torch.Tensor] | None" = None
    # Bookkeeping for video and audio latents: the pixel frame rate and the audio sample rate they decode to.
    fps: float | None = None
    sample_rate: int | None = None


@dataclass
class AudioValue:
    """`waveform` [B, C, S] float32 in -1..1; `labels` names the channels' stems (`["vocals", "drums"]`) when set."""

    waveform: "torch.Tensor"
    sample_rate: int
    labels: list[str] | None = None


@dataclass
class VideoSource:
    """A video kept on disk: frames `start` .. `end` (exclusive; None = to the end) of `path`, decoded on demand."""

    path: Path
    start: int = 0
    end: int | None = None


@dataclass
class VideoValue:
    """`frames` [F, H, W, C] float32 0..1 (storage may be uint8 or fp16 behind it) at `fps` (exact rate
    `fps_num / fps_den` when known), optional `audio`; `frames` may be None while `source` names the frames lazily."""

    frames: "torch.Tensor | None"
    fps: float
    audio: AudioValue | None = None
    source: VideoSource | None = None
    fps_num: int | None = None
    fps_den: int | None = None


@dataclass
class CondEntry:
    cross_attn: "torch.Tensor"
    pooled: "torch.Tensor | None" = None
    # time_ids, guidance, mask, area, strength, ...
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConditioningValue:
    arch: str
    entries: list[CondEntry]


@dataclass
class ModelHandle:
    """Model / Clip / Vae / upscale values: a descriptor the worker's model manager can
    (re)materialise. Never mutate the live module; derive a new descriptor (e.g. add a LoRA patch)."""

    descriptor: dict[str, Any]
    key: str
    arch: str


@dataclass
class ModelFileRef:
    """A resolved `ModelFile<kind>` input. `path` is host-translated (and long-path safe on Windows)."""

    path: Path
    sha256: str | None
    name: str
    kind: str
    arch: str | None


@dataclass
class ModelDirRef:
    """A resolved `ModelDir<kind>` input: a model folder (a Hugging Face or diffusers-style repo with
    `config.json`, sharded weights, tokenizer files, sub-models). `path` is the folder, host-translated
    (and long-path safe on Windows); `sha256` is the content hash over its files."""

    path: Path
    sha256: str | None
    name: str
    kind: str
    arch: str | None

    def file(self, *parts: str) -> Path:
        """A file inside the folder: `ref.file("tokenizer.json")`, `ref.file("text_encoder", "config.json")`."""
        return self.path.joinpath(*parts)

    def config(self, name: str = "config.json") -> dict[str, Any]:
        """A JSON file of the folder, parsed (`config.json` by default)."""
        import json

        return json.loads(self.file(*name.split("/")).read_text(encoding="utf-8"))

    def shards(self, pattern: str = "*.safetensors") -> list[Path]:
        """The weights files of the folder (top level), sorted: `model-00001-of-00002.safetensors`, …"""
        return sorted(self.path.glob(pattern))


@dataclass
class FileValue:
    path: Path
    mime: str
    meta: dict[str, Any] = field(default_factory=dict)
