"""Qwen-Image numbers that the weights cannot give (the release's scheduler and pipeline configs, diffusers
`QwenImagePipeline`). Sizes (width, heads, layers, channels) are read from the file."""

from __future__ import annotations

LATENT_CHANNELS = 16  # the Wan 2.1 / Qwen-Image VAE latent
SPATIAL = 8  # VAE downscale
PATCH = 2  # the transformer packs 2x2 latent cells into one token (64 channels in, 16 x 4 out)
PIXEL_MULTIPLE = SPATIAL * PATCH
ROPE_AXES = (16, 56, 56)

# Text: Qwen2.5-VL-7B, the last hidden state (after the final norm), the template's first 34 tokens dropped, at most 1024
# prompt tokens (the reference tokenises with max_length 1024 + 34 and truncates).
SYSTEM_PROMPT = ("Describe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects "
                 "and background:")
DROP_TOKENS = 34
MAX_TOKENS = 1024

# Sampling: linspace(1, 1/n, n) sigmas, exponential dynamic shift 0.5 at 256 tokens to 0.9 at 8192, stretched to a
# last sigma of 0.02 (scheduler_config.json), true CFG 4, 50 steps (the pipeline's defaults).
SHIFT = {"mode": "dynamic", "base_shift": 0.5, "max_shift": 0.9, "base_seq": 256, "max_seq": 8192, "terminal": 0.02}
STEPS = 50
CFG = 4.0

VARIANTS = {"qwen_image.base": "Qwen-Image", "qwen_image.2512": "Qwen-Image 2512"}


def variant_of(name: str, chosen: str = "auto") -> str:
    """`2512` when chosen, or when `auto` and the file name says 2512; else `base`."""
    if chosen in ("base", "2512"):
        return chosen
    return "2512" if "2512" in name else "base"


def sampling_block() -> dict:
    """The descriptor's `sampling` block (SamplingSpec.of reads it)."""
    return {"kind": "flow", "prediction": "flow", "shift": dict(SHIFT), "guidance": False, "cfg_mode": "true_cfg"}
