"""HuMo numbers the weights cannot give: Phantom-video/HuMo `humo/configs/inference/generate*.yaml`, `scripts/infer_*.sh`,
`humo/generate*.py` and `humo/utils/audio_processor_whisper.py` (Apache-2.0)."""

from __future__ import annotations

from dataclasses import dataclass

from graft_core.families.wan import config as C

FPS = 25.0  # trained on 97-frame clips at 25 fps
FRAMES = 97
SAMPLE_RATE = 16000  # Whisper input
FEATURE_RATE = 50  # Whisper encoder states per second
WINDOW = 8  # audio frames per latent frame (frame 0: 3 zero frames + frames -2..2; then 4 per latent frame +-2)
SHIFT_FRAMES = 2
GROUPS = ((0, 8), (8, 16), (16, 24), (24, 32), (32, 33))  # Whisper hidden states averaged into 5 feature rows
WHISPER_CHUNK = 30 * SAMPLE_RATE  # 30 s per feature-extractor call
NEGATIVE_PROMPT = C.NEGATIVE_PROMPT
MODES = ["auto", "text_image_audio", "text_audio", "text_image"]


@dataclass(frozen=True)
class Variant:
    arch: str
    title: str
    shift: float
    steps: int
    scale_t: float  # text guidance (the Sampler's cfg)
    scale_a: float  # audio guidance
    scale_i: float | None  # image guidance (1.7B only)
    step_change: float | None  # 17B: model time (0..1000) above which the negative pass keeps the image


VARIANTS: dict[str, Variant] = {v.arch: v for v in (
    # generate.yaml + infer_tia.sh: 50 UniPC steps, shift 5, scale_a 5.5, scale_t 5.0, step_change 980.
    Variant("wan21.humo17b", "HuMo 17B", shift=5.0, steps=50, scale_t=5.0, scale_a=5.5, scale_i=None, step_change=980.0),
    # generate_1_7B.yaml + infer_tia_1_7B.sh: scale_t 7.0, scale_i 4.0, scale_a 7.5.
    Variant("wan21.humo1_7b", "HuMo 1.7B", shift=5.0, steps=50, scale_t=7.0, scale_a=7.5, scale_i=4.0, step_change=None),
)}


def variant_of(concat: int) -> str:
    """HuMo 17B: the 14B width with the 20 conditioning channels; HuMo 1.7B: the 1.3B width, no conditioning channels."""
    return "wan21.humo17b" if concat else "wan21.humo1_7b"
