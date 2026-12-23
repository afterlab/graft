"""MiniMax H3-Image numbers the weights cannot give (diffusers `modular_pipelines/minimax_h3_image`, Apache-2.0; SOURCE.md).
Sizes (width, heads, layers, heads of the step-distilled output) are read from the file."""

from __future__ import annotations

LATENT_CHANNELS = 24
SPATIAL = 16  # the H3-Image VAE
PATCH = 2  # latents patchified (1, 2, 2) into 96-wide rows
CANVAS_MULTIPLE = SPATIAL * PATCH  # sides of the generated canvas: multiples of 32
ROPE_SPATIAL_SCALE = 32  # spatial RoPE axes: centred on the unit interval over sqrt(latent area), times 32

# Parallel Decoding Distillation: 6 fixed steps, one output head each; guidance is baked in (no CFG, no negative prompt).
# Files carry their own grid in the metadata ("config" -> transformer.pdd_sigmas); this is the release's.
SIGMAS = (1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0)
STEPS = len(SIGMAS) - 1

# Canvas: an image smaller than this many pixels is generated on a larger canvas of the same aspect and resized back.
MIN_AREA = 2048 * 2048
MAX_AREA = 4096 * 4096

# Edit references: the VAE copy keeps its own size (short edge in [1024, 2048], else scaled to the nearer bound); the
# vision copy the conditioner reads has a short edge of exactly 1024. Both sides rounded to 32.
REFERENCE_SHORT_EDGE = (1024, 2048)
VISION_SHORT_EDGE = (1024, 1024)
REFERENCE_T = 0.999  # the t (1 = clean) reference rows are noised to and held at for every step
MAX_TOKENS = 4096  # tokens kept of the prompt and of each reference label
MAX_PICTURES = 4  # picture inputs of the edit node


def sampling_block(sigmas: tuple[float, ...] = SIGMAS) -> dict:
    """The descriptor's `sampling` block (SamplingSpec.of, GuidanceSpec.of): the saved grid, one pass, the PDD heads."""
    return {"kind": "flow", "prediction": "flow", "shift": {"mode": "sigmas", "list": [float(s) for s in sigmas]}, "guidance": False,
            "cfg_mode": "none", "output_heads": [float(s) for s in sigmas]}


def bound_short_edge(width: int, height: int, low: int, high: int, multiple: int = CANVAS_MULTIPLE) -> tuple[int, int]:
    """(width, height) a reference is resized to: unchanged when its short edge is in [low, high], else scaled (aspect kept)
    so the short edge lands on the nearer bound, both sides rounded to `multiple`."""
    short = min(width, height)
    if low <= short <= high:
        return width, height
    scale = (low if short < low else high) / short
    return max(multiple, round(width * scale / multiple) * multiple), max(multiple, round(height * scale / multiple) * multiple)


def canvas_size(height: int, width: int, min_area: int = MIN_AREA, multiple: int = CANVAS_MULTIPLE) -> tuple[int, int]:
    """(height, width) of the canvas a height x width image is generated on: scaled up to `min_area` when smaller, sides
    rounded to `multiple` (diffusers get_image_canvas_size)."""
    import math

    scale = max(1.0, math.sqrt(min_area / (width * height)))
    return max(multiple, round(height * scale / multiple) * multiple), max(multiple, round(width * scale / multiple) * multiple)
