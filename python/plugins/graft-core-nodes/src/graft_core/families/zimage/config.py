"""Z-Image network sizes, read from the file's shapes (so tiny check files run the real code path), and the release's
sampling facts (Apache-2.0 reference values: Tongyi-MAI/Z-Image, diffusers `ZImageTransformer2DModel` and
`ZImagePipeline`)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")
SEQ_MULTIPLE = 32  # image and caption sequences are padded to a multiple of 32 tokens
ADALN_DIM = 256  # width of the timestep embedding the modulations read (min(dim, 256))
FREQ_DIM = 256  # sinusoidal timestep features
ROPE_THETA = 256.0
T_SCALE = 1000.0
NORM_EPS = 1e-5
PATCH = 2
LATENT_CHANNELS = 16
CAP_DIM = 2560  # Qwen3-4B hidden width
MAX_TOKENS = 512  # text tokens kept per prompt (the reference's max_sequence_length)

# Sampling per variant: Turbo is distilled (one pass, about 8 network calls), Base runs CFG. The sigma shift is the
# FlowMatchEulerDiscreteScheduler's static shift (sigma = s t / (1 + (s - 1) t)).
VARIANTS = {
    "turbo": {"title": "Z-Image Turbo", "shift": 3.0, "steps": 9, "cfg": 1.0},
    "base": {"title": "Z-Image Base", "shift": 6.0, "steps": 30, "cfg": 5.0},
}
# How a file name says its variant (read in lower case, "-" as "_"): turbo when it says turbo (or distill); base when it says
# base as a word, or is an official Base file name, which carries no variant word (z_image_bf16, z_image_int8_convrot,
# z-image-Q4_K_M); any other name (community fine-tunes, mostly of Turbo) is Turbo.
TURBO_WORDS = ("turbo", "distill")
BASE_WORD = r"(^|[^a-z])base([^a-z]|$)"
OFFICIAL_BASE = r"^z_?image(_(bf16|fp16|fp32|fp8\w*|int8\w*|nvfp4|mxfp8|q\d\w*|f16|f32))*$"


@dataclass(frozen=True)
class ZImageConfig:
    dim: int = 3840
    layers: int = 30
    refiners: int = 2
    heads: int = 30
    ffn: int = 10240
    cap_dim: int = CAP_DIM
    in_channels: int = LATENT_CHANNELS
    patch: int = PATCH
    t_mid: int = 1024
    adaln: int = ADALN_DIM

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads

    @property
    def axes_dims(self) -> tuple[int, int, int]:
        """RoPE widths per axis (caption/frame, row, column): (32, 48, 48) for 128-wide heads."""
        d = self.head_dim
        return (d // 4, 3 * d // 8, 3 * d // 8)


def _count(shapes: Mapping[str, tuple[int, ...]], prefix: str) -> int:
    return len({k[len(prefix):].split(".", 1)[0] for k in shapes if k.startswith(prefix)})


def config_from_shapes(shapes: Mapping[str, tuple[int, ...]]) -> ZImageConfig:
    """The network config from original-layout key shapes (prefix stripped). Only rows are read from quantised weights
    (packed formats change the column count)."""
    dim = int(shapes["x_pad_token"][-1])
    head_dim = int(shapes["layers.0.attention.q_norm.weight"][0])
    out = int(shapes["final_layer.linear.weight"][0])
    return ZImageConfig(
        dim=dim,
        layers=_count(shapes, "layers."),
        refiners=_count(shapes, "noise_refiner."),
        heads=dim // head_dim,
        ffn=int(shapes["layers.0.feed_forward.w1.weight"][0]),
        cap_dim=int(shapes["cap_embedder.0.weight"][0]),
        in_channels=out // (PATCH * PATCH),
        t_mid=int(shapes["t_embedder.mlp.0.weight"][0]),
        adaln=int(shapes["t_embedder.mlp.2.weight"][0]),
    )
