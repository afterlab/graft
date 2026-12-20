"""Constants of the HunyuanVideo 1.5 family: arch ids, the release's sampling table and the prompt template.

Sampling per release (hunyuanvideo-community diffusers repos, scheduler / guider configs; the conversion script's
SCHEDULER_CONFIGS and GUIDANCE_CONFIGS): flow matching with a static sigma shift, Euler, CFG on the plain prediction.

| variant | shift | CFG | steps |
|---|---|---|---|
| 480p T2V / I2V | 5 | 6 | 50 |
| 480p T2V / I2V cfg-distilled | 5 | 1 | 50 |
| 720p T2V | 9 | 6 | 50 |
| 720p I2V | 7 | 6 | 50 |
| 720p I2V cfg-distilled | 7 | 1 | 50 |
| 480p I2V step-distilled (MeanFlow) | 7 | 1 | 8 (8-12) |
| 720p super-resolution, distilled (MeanFlow) | 2 | 1 | 6 |
| 1080p super-resolution, distilled (MeanFlow) | 2 | 1 | 8 |

The 480p and 720p files have the same tensors; the variant comes from the file's `model_type` metadata
(`hunyuanvideo1.5_480p_t2v_distilled`, ...) or its name, else the loader's choice. The super-resolution transformers
(`hunyuanvideo1.5_720p_sr_distilled`, `..._1080p_sr_distilled`) have the same blocks and a 98-channel input (`sr.py`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ARCH = "hunyuan_video15"
TITLE = "HunyuanVideo 1.5"
LATENT_CHANNELS = 32
SPATIAL = 16
TEMPORAL = 4
FRAMES_RULE = "4n+1"
PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.", "")

# variant id -> (title, shift, cfg, steps)
VARIANTS: dict[str, tuple[str, float, float, int]] = {
    "480p_t2v": ("480p text to video", 5.0, 6.0, 50),
    "480p_t2v_distilled": ("480p text to video, cfg-distilled", 5.0, 1.0, 50),
    "480p_i2v": ("480p image to video", 5.0, 6.0, 50),
    "480p_i2v_distilled": ("480p image to video, cfg-distilled", 5.0, 1.0, 50),
    "480p_i2v_step_distilled": ("480p image to video, step-distilled", 7.0, 1.0, 8),
    "720p_t2v": ("720p text to video", 9.0, 6.0, 50),
    "720p_t2v_distilled": ("720p text to video, cfg-distilled", 9.0, 1.0, 50),
    "720p_i2v": ("720p image to video", 7.0, 6.0, 50),
    "720p_i2v_distilled": ("720p image to video, cfg-distilled", 7.0, 1.0, 50),
    "720p_sr_distilled": ("720p super-resolution, distilled", 2.0, 1.0, 6),
    "1080p_sr_distilled": ("1080p super-resolution, distilled", 2.0, 1.0, 8),
}

# The system turn of diffusers' HunyuanVideo15Pipeline (its source writes it with line continuations, so each item is
# preceded by the 8 spaces of the continued line); the first 108 tokens of the rendered template are dropped.
SYSTEM_MESSAGE = (
    "You are a helpful assistant. Describe the video by detailing the following aspects:         "
    "1. The main content and theme of the video.         "
    "2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects.         "
    "3. Actions, events, behaviors temporal relationships, physical movement changes of the objects.         "
    "4. background environment, light, style and atmosphere.         "
    "5. camera angles, movements, and transitions used in the video."
)
CROP_TOKENS = 108
MAX_TOKENS = 1000  # prompt tokens kept after the crop
GLYPH_TOKENS = 256  # byT5 tokens
VISION_TOKENS = 729  # SigLIP so400m-patch14-384 tokens
# quoted text, straight or curly double quotes (diffusers extract_glyph_texts)
GLYPH_PATTERN = re.compile('"(.*?)"|' + chr(0x201C) + "(.*?)" + chr(0x201D))


# How a file name says its variant, in the order variant_of reads it (the manifest's sampling variants hold the same):
# step-distilled first, then 720p before 480p, image to video before text to video, cfg-distilled before not. A
# super-resolution file is known by its shapes; its release name says _sr. A name without any of them is 480p_t2v.
NAME_WORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("1080p_sr_distilled", ("1080p _sr",)),
    ("720p_sr_distilled", ("_sr",)),
    ("480p_i2v_step_distilled", ("step_distill",)),
    ("720p_i2v_distilled", ("720p i2v distill",)),
    ("720p_i2v", ("720p i2v",)),
    ("720p_t2v_distilled", ("720p distill",)),
    ("720p_t2v", ("720p",)),
    ("480p_i2v_distilled", ("i2v distill",)),
    ("480p_i2v", ("i2v",)),
    ("480p_t2v_distilled", ("distill",)),
)


def variant_of(name: str, metadata: Mapping[str, Any] | None = None, *, meanflow: bool = False, sr: bool = False) -> str:
    """The release variant from the file's `model_type` metadata or its name (`480p` unless it says 720p; `i2v`,
    `distilled` / `step_distilled` as written). A super-resolution file (98-channel input) is the 1080p one when it says
    so, else the 720p one; another MeanFlow file (time_r_in) is the 480p I2V step-distilled one."""
    texts = [str((metadata or {}).get("model_type") or ""), Path(name).stem]
    low = " ".join(texts).lower().replace("-", "_")
    if sr:
        return "1080p_sr_distilled" if "1080p" in low else "720p_sr_distilled"
    if meanflow:
        return "480p_i2v_step_distilled"
    if "step_distill" in low:
        return "480p_i2v_step_distilled"
    res = "720p" if "720p" in low else "480p"
    task = "i2v" if "i2v" in low else "t2v"
    tail = "_distilled" if "distill" in low else ""
    return f"{res}_{task}{tail}"


def glyph_text(prompt: str) -> str | None:
    """The byT5 input of a prompt (diffusers `extract_glyph_texts`): every quoted text, de-duplicated when there are
    several, as `Text "a". Text "b". `; None when the prompt quotes nothing."""
    found = [a or b for a, b in GLYPH_PATTERN.findall(prompt)]
    if len(found) > 1:
        found = list(dict.fromkeys(found))
    if not found:
        return None
    return ". ".join(f'Text "{t}"' for t in found) + ". "
