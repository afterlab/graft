"""Wan numbers the weights cannot give: the release configs of Wan-Video/Wan2.1 and Wan2.2 (`wan/configs/*.py`,
`generate.py`). Sizes (width, layers, heads, input channels, image projection) are read from the file."""

from __future__ import annotations

from dataclasses import dataclass

PATCH = (1, 2, 2)  # (frames, height, width) of one token
HEAD_DIM = 128  # every release: heads = width / 128
TEXT_LEN = 512  # umT5 tokens the network attends to (shorter prompts are zero-padded to this)
FRAMES_RULE = "4n+1"  # pixel frames per clip: 4 per latent frame after the first
NUM_TRAIN_TIMESTEPS = 1000

# Latent spaces: the Wan 2.1 VAE (16 channels, /8) and the Wan 2.2 VAE (48 channels, /16).
WAN21_LATENT = {"channels": 16, "downscale": 8, "size_step": 16, "max_pixels": 1024 * 1024, "kind": "video", "temporal": 4, "frames_rule": FRAMES_RULE}
WAN22_LATENT = {"channels": 48, "downscale": 16, "size_step": 32, "max_pixels": 1024 * 1024, "kind": "video", "temporal": 4, "frames_rule": FRAMES_RULE}
FPS = {"wan21": 16.0, "wan22": 24.0}  # what the clips of a latent space play at

# The release's default negative prompt (`sample_neg_prompt` of the Wan configs, used as written).
NEGATIVE_PROMPT = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
                   "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"
                   "三条腿，背景人很多，倒着走")


@dataclass(frozen=True)
class Variant:
    arch: str  # dotted arch id below its family root
    title: str
    shift: float  # sigma shift of the flow schedule
    cfg: float
    steps: int
    fps: float
    experts: tuple[dict, ...] | None = None  # two-expert MoE (Wan 2.2 A14B): high noise first


VARIANTS: dict[str, Variant] = {v.arch: v for v in (
    # Wan 2.1: t2v 50 steps, guide 5, shift 5 (the 1.3B model is recommended at shift 8 to 12 with guide 6); i2v 40 steps,
    # guide 5, shift 5; flf2v 50 steps, guide 5, shift 16.
    Variant("wan21.t2v1_3b", "Wan 2.1 T2V 1.3B", shift=8.0, cfg=6.0, steps=50, fps=16.0),
    Variant("wan21.t2v14b", "Wan 2.1 T2V 14B", shift=5.0, cfg=5.0, steps=50, fps=16.0),
    Variant("wan21.i2v14b", "Wan 2.1 I2V 14B", shift=5.0, cfg=5.0, steps=40, fps=16.0),
    Variant("wan21.flf2v14b", "Wan 2.1 FLF2V 14B", shift=16.0, cfg=5.0, steps=50, fps=16.0),
    # Wan 2.2 A14B: two experts with a hand-off at a boundary of the model time, guide (low, high) per expert, 40 steps.
    Variant("wan21.a14b_t2v", "Wan 2.2 T2V A14B", shift=12.0, cfg=4.0, steps=40, fps=16.0,
            experts=({"role": "high", "from_t": 1.0, "until_t": 0.875, "cfg": 4.0},
                     {"role": "low", "from_t": 0.875, "until_t": 0.0, "cfg": 3.0})),
    Variant("wan21.a14b_i2v", "Wan 2.2 I2V A14B", shift=5.0, cfg=3.5, steps=40, fps=16.0,
            experts=({"role": "high", "from_t": 1.0, "until_t": 0.9, "cfg": 3.5},
                     {"role": "low", "from_t": 0.9, "until_t": 0.0, "cfg": 3.5})),
    # Wan 2.2 TI2V 5B: 50 steps, guide 5, shift 5, 24 fps.
    Variant("wan22.ti2v5b", "Wan 2.2 TI2V 5B", shift=5.0, cfg=5.0, steps=50, fps=24.0),
)}

CHOICES = ["auto", "wan2.1", "wan2.2_high_noise", "wan2.2_low_noise"]
_WAN22_WORDS = ("wan2.2", "wan2_2", "wan22", "a14b", "high_noise", "low_noise", "highnoise", "lownoise", "high-noise", "low-noise")


def expert_role(name: str, chosen: str = "auto") -> str | None:
    """`high` / `low` for a Wan 2.2 A14B expert (set by the node, else read from the file name), None otherwise."""
    if chosen == "wan2.2_high_noise":
        return "high"
    if chosen == "wan2.2_low_noise":
        return "low"
    if chosen == "wan2.1":
        return None
    low = name.lower()
    if any(w in low for w in ("low_noise", "lownoise", "low-noise", "_low.", "-low.", "_low_", "-low-")):
        return "low"
    if any(w in low for w in ("high_noise", "highnoise", "high-noise", "_high.", "-high.", "_high_", "-high-")):
        return "high"
    return "high" if any(w in low for w in _WAN22_WORDS) else None


def variant_of(model_type: str, dim: int, name: str, chosen: str = "auto") -> tuple[str, str | None]:
    """(variant arch, expert role) of a network: `model_type` from the shapes (t2v | i2v | flf2v | ti2v), the name and the
    node's choice tell Wan 2.1 14B from the Wan 2.2 A14B experts (the same shapes)."""
    if model_type == "ti2v":
        return "wan22.ti2v5b", None
    if model_type == "flf2v":
        return "wan21.flf2v14b", None
    if model_type == "i2v_a14b":  # 36 input channels and no CLIP projection: only Wan 2.2 I2V A14B
        return "wan21.a14b_i2v", expert_role(name, chosen) or "high"
    if model_type == "i2v":
        return "wan21.i2v14b", None
    role = expert_role(name, chosen)
    if role:
        return "wan21.a14b_t2v", role
    return ("wan21.t2v1_3b" if dim < 4096 else "wan21.t2v14b"), None


def sampling_of(arch: str) -> Variant:
    """The variant of `arch` (or of its family root: the first variant of that root)."""
    if arch in VARIANTS:
        return VARIANTS[arch]
    root = arch.split(".")[0]
    return next(v for v in VARIANTS.values() if v.arch.startswith(root + "."))
