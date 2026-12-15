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

VARIANTS = {"qwen_image.base": "Qwen-Image", "qwen_image.2512": "Qwen-Image 2512", "qwen_image.edit_2509": "Qwen-Image-Edit 2509",
            "qwen_image.edit_2511": "Qwen-Image-Edit 2511", "qwen_image.layered": "Qwen-Image-Layered"}
CHOICES = ("base", "2512", "edit_2509", "edit_2511", "layered")

# Edit 2509 / 2511 (diffusers `QwenImageEditPlusPipeline`): up to 3 condition pictures, each read by the text encoder at
# the 384x384 area and VAE-encoded at the 1024x1024 area (sides multiples of 32) as reference tokens after the target's
# (RoPE frame 1, 2, 3); a "Picture N: " block per picture before the prompt, the edit system turn, its 64 tokens dropped,
# no truncation. 2511 modulates the reference tokens at t = 0 (`zero_cond_t`). 40 steps, true CFG 4, the same shift.
EDIT_SYSTEM_PROMPT = ("Describe the key features of the input image (color, shape, size, texture, objects, background), then explain how "
                      "the user's text instruction should alter or modify the image. Generate a new image that meets the user's "
                      "requirements while maintaining consistency with the original input where appropriate.")
EDIT_DROP_TOKENS = 64
EDIT_PICTURES = 3
CONDITION_AREA = 384 * 384
VAE_AREA = 1024 * 1024
AREA_MULTIPLE = 32
EDIT_STEPS = 40

# Layered (diffusers `QwenImageLayeredPipeline`): the input picture (RGBA VAE) at the 640 or 1024 bucket's area as a
# condition frame after `layers + 1` target frames (frame 0 is the recomposed picture, the rest the RGBA layers; the
# condition frame takes RoPE frame -1), the addition_t embedding of index 0, a linear time shift mu = sqrt(condition
# tokens / 256) with no terminal, 50 steps, true CFG 4 with the norm rescale (the model card's cfg_normalize).
LAYERS = 4
RESOLUTIONS = (640, 1024)
RESOLUTION = 640
LAYERED_STEPS = 50
LAYERED_BASE_TOKENS = 256  # (256 / 16) ** 2: mu = sqrt(tokens / 256)


def variant_of(name: str, chosen: str = "auto", layered: bool = False, zero_cond: bool = False) -> str:
    """The variant: as chosen, else `layered` for a file with the Layered embedding, `edit_2511` for a file with the 2511
    marker tensor, else from the file name (edit 2511 / 2509, plain "edit" is 2509's pipeline, 2512), else `base`."""
    if chosen in CHOICES:
        return chosen
    low = name.lower()
    if layered or "layered" in low:
        return "layered"
    if zero_cond:
        return "edit_2511"
    if "edit" in low:
        return "edit_2511" if "2511" in low else "edit_2509"
    return "2512" if "2512" in low else "base"


def sampling_block(variant: str = "base") -> dict:
    """The descriptor's `sampling` block (SamplingSpec.of reads it). Layered samples unshifted here: its linear shift
    depends on the condition frame and is applied by the `qwen_image.layered_shift` sampler hook (layered.py)."""
    shift = {"mode": "none"} if variant == "layered" else dict(SHIFT)
    return {"kind": "flow", "prediction": "flow", "shift": shift, "guidance": False, "cfg_mode": "true_cfg"}
