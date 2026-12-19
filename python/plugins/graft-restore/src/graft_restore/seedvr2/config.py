"""SeedVR2 network configs read from checkpoint shapes (nothing is taken from a file name).

Two transformer generations ship:

- 3B (the release's `models/dit_v2`): 32 blocks of width 2560, the first 10 with separate video and text weights
  (`.vid.` / `.txt.`), the others shared (`.all.`); SwiGLU MLPs without bias; rotary positions shared between video
  and text ("mmrope3d", language frequencies, text tokens before the video in time); an output RMSNorm with its own
  modulation; the last block skips the text branch's modulation and MLP.
- 7B (`models/dit`): 36 blocks of width 3072, all with separate weights; GELU (tanh) MLPs with bias; rotary positions on
  the video only (pixel frequencies over -1..1 per axis); no output norm.

Both: patch 1x2x2 over a channels-last latent of 16 noise + 16 condition + 1 mask channels, window attention with (4, 3, 3)
windows per 720p-equivalent frame, alternating plain and half-shifted windows, the text tokens joining every window.
The VAE is the release's causal 3-D VAE (8x spatial, 4x temporal, 16 latent channels, scaling factor 0.9152).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

PATCH = (1, 2, 2)
WINDOW = (4, 3, 3)
NORM_EPS = 1e-5
TIMESTEP = 1000.0  # the one Euler step from t = T (the release: uniform trailing timesteps, 1 step, T = 1000)
VAE_SCALE = 0.9152
VAE_SPATIAL, VAE_TEMPORAL, VAE_LATENT = 8, 4, 16
_IGNORED_SUFFIX = ".rope.rope.freqs"  # saved rotary frequencies (recomputed exactly; fp8 files store them lossily)
COND_KEYS = ("positive_conditioning", "negative_conditioning")  # text embeddings the repackaged files carry


@dataclass
class DiTConfig:
    version: int  # 2 = the 3B generation, 1 = the 7B one
    dim: int
    txt_in_dim: int
    emb_hidden: int
    heads: int
    head_dim: int
    in_channels: int
    out_channels: int
    num_layers: int
    mm: list[bool] = field(default_factory=list)  # per block: separate video / text weights
    swiglu: bool = True
    mlp_hidden: int = 0
    mlp_bias: bool = False
    out_norm: bool = True
    mm_rope: bool = True  # text shares the rotary positions (3B); else video-only pixel rope (7B)
    rope_axis_dim: int = 42
    last_vid_only: bool = True

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "DiTConfig":
        return cls(**data)


def _shape(header: dict[str, Any], key: str) -> tuple[int, ...]:
    v = header[key]
    return tuple(getattr(v, "shape", v))


def is_dit(header: dict[str, Any]) -> bool:
    return "vid_in.proj.weight" in header and "emb_in.proj_out.weight" in header and "txt_in.weight" in header


def dit_config(header: dict[str, Any]) -> DiTConfig:
    """The transformer's config from tensor shapes; raises KeyError/ValueError on a header that is not SeedVR2."""
    if not is_dit(header):
        raise ValueError("not a SeedVR2 transformer (no vid_in / emb_in / txt_in tensors)")
    dim, patch_in = _shape(header, "vid_in.proj.weight")
    out_patch = _shape(header, "vid_out.proj.weight")[0]
    t, h, w = PATCH
    if patch_in % (t * h * w) or out_patch % (t * h * w):
        raise ValueError("vid_in / vid_out widths are not a multiple of the 1x2x2 patch")
    layers = 1 + max(int(k.split(".")[1]) for k in header if k.startswith("blocks."))
    mm = []
    for i in range(layers):
        if f"blocks.{i}.attn.proj_qkv.vid.weight" in header:
            mm.append(True)
        elif f"blocks.{i}.attn.proj_qkv.all.weight" in header:
            mm.append(False)
        else:
            raise ValueError(f"block {i} has no attention weights")
    first = "vid" if mm[0] else "all"
    head_dim = _shape(header, f"blocks.0.attn.norm_q.{first}.weight")[0]
    qkv = _shape(header, f"blocks.0.attn.proj_qkv.{first}.weight")[0]
    if qkv % (3 * head_dim):
        raise ValueError("attention width is not a multiple of 3 x head width")
    swiglu = f"blocks.0.mlp.{first}.proj_in_gate.weight" in header
    mlp_hidden = _shape(header, f"blocks.0.mlp.{first}.proj_in.weight")[0]
    out_norm = "vid_out_norm.weight" in header
    version = 2 if (out_norm or swiglu or not all(mm)) else 1
    return DiTConfig(
        version=version, dim=dim, txt_in_dim=_shape(header, "txt_in.weight")[1], emb_hidden=_shape(header, "emb_in.proj_in.weight")[0],
        heads=qkv // (3 * head_dim), head_dim=head_dim, in_channels=patch_in // (t * h * w), out_channels=out_patch // (t * h * w),
        num_layers=layers, mm=mm, swiglu=swiglu, mlp_hidden=mlp_hidden, mlp_bias=f"blocks.0.mlp.{first}.proj_in.bias" in header,
        out_norm=out_norm, mm_rope=version == 2,
        # 3B: rope_dim = head width split over 3 axes; 7B: half the head width split over 3 axes
        rope_axis_dim=(head_dim // 3) if version == 2 else (head_dim // 2) // 3,
        last_vid_only=version == 2,
    )


def ignored_keys(header: dict[str, Any]) -> list[str]:
    """Keys of a transformer file that are not network weights: saved rope frequencies and embedded text conditioning."""
    return [k for k in header if k.endswith(_IGNORED_SUFFIX) or k in COND_KEYS]


def is_vae(header: dict[str, Any]) -> bool:
    w = header.get("decoder.conv_in.weight")
    return w is not None and len(_shape(header, "decoder.conv_in.weight")) == 5 and "decoder.up_blocks.0.upsamplers.0.upscale_conv.weight" in header


@dataclass
class VAEConfig:
    channels: list[int]
    latent: int
    layers: int  # resnets per encoder block (the decoder has one more)
    groups: int = 32
    has_encoder: bool = True

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "VAEConfig":
        return cls(**data)


def vae_config(header: dict[str, Any]) -> VAEConfig:
    if not is_vae(header):
        raise ValueError("not a SeedVR2 video VAE (no 3-D decoder.conv_in / upscale_conv)")
    latent = _shape(header, "decoder.conv_in.weight")[1]
    up = sorted({int(k.split(".")[2]) for k in header if k.startswith("decoder.up_blocks.")})
    # decoder up block i has reversed(channels)[i] outputs
    rev = [_shape(header, f"decoder.up_blocks.{i}.resnets.0.conv2.weight")[0] for i in up]
    resnets = 1 + max(int(k.split(".")[4]) for k in header if k.startswith("decoder.up_blocks.0.resnets."))
    return VAEConfig(channels=list(reversed(rev)), latent=latent, layers=resnets - 1,
                     has_encoder="encoder.conv_in.weight" in header)
