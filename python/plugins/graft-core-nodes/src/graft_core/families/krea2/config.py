"""Krea 2 numbers the weights cannot give (diffusers' Krea2Pipeline and the Raw model card, SOURCE.md). Sizes (width,
heads, layers, text fusion) are read from the file."""

from __future__ import annotations

LATENT_CHANNELS = 16  # the Qwen-Image VAE (Wan 2.1 layout), f8
SPATIAL = 8
PATCH = 2  # latents are packed 2x2 into 64-channel tokens
PIXEL_MULTIPLE = SPATIAL * PATCH
ROPE_AXES = (32, 48, 48)
ROPE_THETA = 1000
EPS = 1e-5

# Text conditioning: hidden states 2, 5, ..., 35 of Qwen3-VL-4B (0 is the embedding output).
TEXT_LAYERS = tuple(range(2, 36, 3))
MAX_TOKENS = 512  # text tokens the transformer reads, after the system prefix is dropped
PREFIX_TOKENS = 34  # the system prefix ("... objects and background:" plus "<|im_start|>user\n")
SUFFIX_TOKENS = 5  # "<|im_end|>\n<|im_start|>assistant\n", after the padding

# Raw: resolution-aware exponential shift, mu linear from 0.5 at 256 tokens to 1.15 at 6400.
RAW_SHIFT = {"mode": "dynamic", "base_shift": 0.5, "max_shift": 1.15, "base_seq": 256, "max_seq": 6400}
# Turbo (the few-step distilled checkpoint): a fixed mu of 1.15 at every size.
TURBO_SHIFT = {"mode": "fixed", "mu": 1.15}

# Krea writes guidance g as v = c + g (c - u); CFG is g + 1, as on every other model: the release's 3.5 is CFG 4.5, its 0 is CFG 1 (one pass).
RAW_STEPS, RAW_CFG = 52, 4.5  # the Raw model card (the shipped default)
RAW_PRESET_STEPS, RAW_PRESET_CFG = 28, 5.5  # diffusers' Krea2Pipeline docs (the "28 steps" template preset)
TURBO_STEPS, TURBO_CFG = 8, 1.0

VARIANTS = ("turbo", "raw")
TURBO_WORD = "turbo"  # a file whose name says it is Turbo (inspect.variant_of); any other is Raw


def sampling_block(variant: str) -> dict:
    """The descriptor's `sampling` block of a variant (SamplingSpec.of and GuidanceSpec.of read it)."""
    shift = TURBO_SHIFT if variant == "turbo" else RAW_SHIFT
    return {"kind": "flow", "prediction": "flow", "shift": dict(shift), "guidance": False, "cfg_mode": "from_cond"}
