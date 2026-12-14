"""Qwen-Image 2.1 numbers that the weights cannot give (the release's transformer, scheduler and pipeline configs,
configs/qwen_image21/SOURCE.md). Sizes (width, heads, layers, channels) are read from the file."""

from __future__ import annotations

LATENT_CHANNELS = 64
SPATIAL = 16  # VAE downscale; the transformer reads the latent unpatched, one token per 16x16 pixels
PIXEL_MULTIPLE = 32  # the pipeline rounds sides to 2 x 16 (each vision slot is a 2x2 group of latent tokens)
HEAD_DIM = 128
ROPE_AXES = (16, 56, 56)
ROPE_THETA = 10000
EPS = 1e-6
MLP_RATIO = 3

SYSTEM_PROMPT = "Comprehend and analyze the provided prompt."

# Base: 40 steps of linspace(1, 1/n, n), exponential dynamic shift 0.5 at 256 tokens to 0.9 at 8192, stretched to a last
# sigma of 0.02 (scheduler_config.json of the base release).
BASE_SHIFT = {"mode": "dynamic", "base_shift": 0.5, "max_shift": 0.9, "base_seq": 256, "max_seq": 8192, "terminal": 0.02}
BASE_STEPS = 40
# Turbo: the release's own sample_sigmas (model_index.json), unshifted, one network call each, no guidance.
TURBO_SIGMAS = (1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568)
TURBO_SHIFT = {"mode": "sigmas", "list": list(TURBO_SIGMAS)}
TURBO_STEPS = len(TURBO_SIGMAS)

VARIANTS = ("base", "turbo")


def sampling_block(variant: str) -> dict:
    """The descriptor's `sampling` block of a variant (SamplingSpec.of reads it)."""
    shift = TURBO_SHIFT if variant == "turbo" else BASE_SHIFT
    return {"kind": "flow", "prediction": "flow", "shift": dict(shift), "guidance": False}
