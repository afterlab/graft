"""SenseNova U1.6 numbers the weights do not give: the release's config.json and the defaults of its example scripts
(OpenSenseNova/SenseNova-U1 at 79389c58, SOURCE.md). Sizes (width, layers, heads, the vision width) are read from the file.
"""

from __future__ import annotations

import math

ARCH = "sensenova_u16"
TITLE = "SenseNova U1.6"

# Pictures: a 16-pixel patch embedding merged 2 x 2 into one language-model token (32 x 32 pixels a token).
PATCH = 16
MERGE = 2
TOKEN_PIXELS = PATCH * MERGE  # 32
MIN_PIXELS, MAX_PIXELS = 65_536, 16_777_216  # what the model takes (config.json min_pixels / max_pixels)

# Sampling (examples/t2i, examples/editing, examples/interleave): 50 steps, CFG 4, timestep shift 3, euler on the x
# prediction, v = (x - z) / max(1 - t, t_eps).
STEPS = 50
CFG = 4.0
SHIFT = 3.0
T_EPS = 0.02  # t2i_generate / it2i_generate / interleave_gen's default (config.json's 0.05 is overwritten by it)
SEED = 42  # the example scripts' DEFAULT_SEED

# Noise: noise_scale * randn, the scale by resolution (config.json noise_scale_mode "resolution"): sqrt(tokens / 64), at most 16;
# the noise-scale embedder reads scale / 16.
NOISE_SCALE = 1.0
NOISE_BASE_TOKENS = 64
NOISE_MAX = 16.0

# Buckets (sensenova_u1.utils.resolutions): a pixel budget of 1m to 16m (m = 1024 x 1024) and an aspect ratio of 1:3 to 3:1, each
# side down to the 32-pixel grid. The scripts' default is 4m at 9:16.
BUCKETS = ("1m", "2m", "4m", "8m", "12m", "16m")
BUCKET = "4m"
ASPECTS = ("1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16", "21:9", "9:21", "3:1", "1:3")
ASPECT = "9:16"

# Editing (examples/editing/inference.py): every input picture to at most 2048 x 2048 pixels (two at full size, more share
# 2 x 2048^2), Lanczos; the output at the first input's aspect ratio and 2048 x 2048 pixels, on the 32-pixel grid.
EDIT_TARGET_PIXELS = 2048 * 2048
EDIT_INPUT_PIXELS = 2048 * 2048
EDIT_MIN_INPUT_PIXELS = 512 * 512
# The model's own preprocessing of an input picture (load_image_native in it2i_generate / interleave_gen).
INPUT_MIN_PIXELS = 512 * 512

# Self-correction (examples/interleave/self_correction.py): the generation system message, thinking off, the interleave size
# rule (the first input picture through smart_resize with at most 4 x 2048^2 / 8 pixels; else the 4m 9:16 bucket).
INTERLEAVE_MAX_PIXELS = (4 * 2048 * 2048) // 8
MAX_NEW_TOKENS = 8192

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Tokens of the release's tokenizer (added_tokens.json).
IMG_START, IMG_END, IMG_CONTEXT = "<img>", "</img>", "<IMG_CONTEXT>"
THINK_END = "</think>"
EOS = "<|im_end|>"

SYSTEM_MESSAGE_FOR_GEN = (
    "You are an image generation and editing assistant that accurately understands and executes "
    "user intent.\n\nYou support two modes:\n\n1. Think Mode:\nIf the task requires reasoning, you "
    "MUST start with a <think></think> block. Put all reasoning inside the block using plain text. "
    "DO NOT include any image tags. Keep it reasonable and directly useful for producing the final "
    "image.\n\n2. Non-Think Mode:\nIf no reasoning is needed, directly produce the final image.\n\n"
    "Task Types:\n\nA. Text-to-Image Generation:\n"
    "- Generate a high-quality image based on the user's description.\n"
    "- Ensure visual clarity, semantic consistency, and completeness.\n"
    "- DO NOT introduce elements that contradict or override the user's intent.\n\n"
    "B. Image Editing:\n"
    "- Use the provided image(s) as input or reference for modification or transformation.\n"
    "- The result can be an edited image or a new image based on the reference(s).\n"
    "- Preserve all unspecified attributes unless explicitly changed.\n\n"
    "General Rules:\n"
    "- For any visible text in the image, follow the language specified for the rendered text in "
    "the user's description, not the language of the prompt. If no language is specified, use the "
    "user's input language."
)

# Step LoRAs: the release's adapters are made for this many steps at CFG 1 (the LoRA card's ComfyUI settings).
STEP_LORAS = {"8step": 8, "4step": 4}


def bucket_pixels(bucket: str) -> int:
    """'4m' -> 4 x 1024^2 (1m to 16m, decimals allowed as the release's parser takes them)."""
    text = str(bucket).strip().lower()
    if not text.endswith("m"):
        raise ValueError(f"a bucket is a pixel budget such as 4m, not {bucket!r}")
    amount = float(text[:-1])
    if not 1.0 <= amount <= 16.0:
        raise ValueError(f"a bucket is 1m to 16m, not {bucket!r}")
    return int(amount * 1024 * 1024)


def bucket_size(bucket: str, aspect: str) -> tuple[int, int]:
    """The release's `calculate_image_size`: (width, height) on the 32-pixel grid for a pixel budget and W:H."""
    w, _, h = str(aspect).partition(":")
    if not (w.isdecimal() and h.isdecimal()) or min(int(w), int(h)) == 0 or max(int(w), int(h)) > 3 * min(int(w), int(h)):
        raise ValueError(f"an aspect ratio is W:H from 1:3 to 3:1, not {aspect!r}")
    wr, hr, budget, cell = int(w), int(h), bucket_pixels(bucket), TOKEN_PIXELS * TOKEN_PIXELS
    return TOKEN_PIXELS * math.isqrt(budget * wr // (cell * hr)), TOKEN_PIXELS * math.isqrt(budget * hr // (cell * wr))


def smart_resize(height: int, width: int, factor: int = TOKEN_PIXELS, min_pixels: int = MIN_PIXELS, max_pixels: int = 4194304) -> tuple[int, int]:
    """The release's `smart_resize` (from Qwen2.5-VL): (height, width) divisible by `factor`, the aspect kept, the area within
    [min_pixels, max_pixels]."""
    if max(height, width) / max(1, min(height, width)) > 200:
        raise ValueError(f"an aspect ratio above 200 ({width}x{height})")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def check_size(width: int, height: int, what: str = "The picture") -> str | None:
    """Why an output size is one the model does not take, or None."""
    if width % TOKEN_PIXELS or height % TOKEN_PIXELS:
        return f"{what} is {width}x{height}: SenseNova U1.6 makes pictures whose sides are multiples of {TOKEN_PIXELS} pixels"
    if not MIN_PIXELS <= width * height <= MAX_PIXELS:
        return (f"{what} is {width}x{height} ({width * height:,} pixels): SenseNova U1.6 makes pictures of {MIN_PIXELS:,} to "
                f"{MAX_PIXELS:,} pixels (256x256 to 4096x4096)")
    return None


def noise_scale(token_h: int, token_w: int) -> float:
    """The resolution noise scale of a picture of token_h x token_w tokens."""
    return min(math.sqrt(token_h * token_w / NOISE_BASE_TOKENS) * NOISE_SCALE, NOISE_MAX)
