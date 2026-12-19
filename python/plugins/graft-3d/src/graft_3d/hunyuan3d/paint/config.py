"""Hunyuan3D 2.1 paint: the release folder's layout, its configuration and the conventions its weights leave open.

The release folder (`hunyuan3d-paintpbr-v2-1`) is a diffusers-style pipeline folder: `model_index.json`, `unet/` (one pickled
state dict holding the multi-view UNet under `unet.` and the reference UNet under `unet_dual.`, with its `config.json`) and
`vae/` (an SD 2.x KL autoencoder). Its `text_encoder/`, `image_encoder/` and `tokenizer/` are not used: the UNet carries
learned prompt embeddings for each material. The image prompt goes through a DINOv2 ViT-g/14 (a separate Hugging Face folder).
The sampler is DDIM with v-prediction on the zero-terminal-SNR scaled-linear schedule (`scheduler/scheduler_config.json`).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import graft as g

ARCH = "hunyuan3d_paint"
VAE_ARCH = "hunyuan3d_paint_vae"
DINO_ARCH = "dinov2"
INDEX_CLASS = "HunyuanPaintPipeline"
WEIGHT_NAMES = ("diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.bin")
VAE_SCALE = 0.18215
MATERIALS = ("albedo", "mr")
CONTEXT_DIM = 1024  # learned prompt embeddings and the projected DINOv2 tokens
DINO_TOKENS_PER_FEATURE = 4  # image_proj_model_dino: one DINOv2 feature -> 4 context tokens

# The scheduler of the release (scheduler/scheduler_config.json); read from the folder when present.
SCHEDULER = {"num_train_timesteps": 1000, "beta_start": 0.00085, "beta_end": 0.012, "beta_schedule": "scaled_linear",
             "prediction_type": "v_prediction", "timestep_spacing": "trailing", "rescale_betas_zero_snr": True, "steps_offset": 1,
             "set_alpha_to_one": True}


@dataclass(frozen=True)
class Conventions:
    """Choices the checkpoint layout and the reports leave open; `python -m graft_3d.hunyuan3d.paint.probe` scores the alternatives.

    cond_order: order of the two geometry latents after the noisy latent in the 12 input channels.
    normal_space: normals of the geometry views in world space (canonical) or in each camera's frame.
    frame: axes of the world-space normals and the positions the model reads: `z_up` = (x, -z, y) of Graft's y-up mesh, or the
        mesh's own (`y_up`).
    background: value of the geometry maps outside the object (white, black or mid grey); the painted views have mid grey there too.
    ortho_half: half-height of the orthographic views over the mesh normalised to [-1, 1]^3.
    rope: rotary positions in the multi-view attention from each token's voxel of the position map (`3d`) or none.
    rope_cells: voxels per token along an axis: a level with s x s tokens per view counts on a grid of (s rope_cells)^3.
    ref_feature: what the reference UNet hands to the reference attention: the normalised input of its self-attention
        (`norm`) or the hidden state before that norm (`hidden`).
    ref_mr_query: the metallic-roughness branch reuses the albedo branch's reference attention weights (`shared`, its own
        value projection only, as the layout has no `to_q_mr` there) or queries with its own hidden states (`own`).
    ref_values: the albedo and metallic-roughness values of the reference attention are joined to one vector, split into heads
        and each head halved between the materials (`joined`), or each material's values are split on their own (`separate`).
    dino_tokens: every DINOv2 token (class token first) or the class token only goes through the projection.
    dino_size: DINOv2 input size (224 is the folder's image-processor default).
    ref_timestep: timestep of the single reference UNet pass.
    negative: classifier-free guidance negative: the reference latent and DINOv2 features zeroed (`zero`), or the
        reference and image attentions left out (`drop`).
    """

    cond_order: str = "normal_position"
    normal_space: str = "world"
    frame: str = "z_up"
    background: str = "gray"
    ortho_half: float = 1.1
    rope: str = "3d"
    rope_cells: int = 8
    ref_feature: str = "norm"
    ref_mr_query: str = "shared"
    ref_values: str = "joined"
    dino_tokens: str = "all"
    dino_size: int = 224
    ref_timestep: int = 0
    negative: str = "zero"

    CHOICES = {"cond_order": ("normal_position", "position_normal"), "normal_space": ("world", "view"), "frame": ("z_up", "y_up"),
               "background": ("gray", "white", "black"), "ortho_half": (1.1, 1.0, 1.2), "rope": ("3d", "none"), "rope_cells": (8, 1, 2, 4, 16),
               "ref_feature": ("norm", "hidden"), "ref_mr_query": ("shared", "own"), "ref_values": ("joined", "separate"), "dino_tokens": ("all", "cls"),
               "dino_size": (224, 518), "ref_timestep": (0,), "negative": ("zero", "drop")}

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any] | None) -> "Conventions":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (data or {}).items() if k in names})

    def but(self, **changes: Any) -> "Conventions":
        return replace(self, **changes)

    def check(self) -> "Conventions":
        for k, allowed in self.CHOICES.items():
            v = getattr(self, k)
            if not isinstance(v, (int, float)) and v not in allowed:
                raise g.UserError(f"Hunyuan3D paint convention {k} must be one of {list(allowed)}, got {v!r}")
        return self


def background_value(conv: Conventions) -> float:
    return {"white": 1.0, "black": 0.0, "gray": 0.5}[conv.background]


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def weight_file(folder: Path, sub: str) -> Path:
    """`<folder>/<sub>/diffusion_pytorch_model.{safetensors,bin}`."""
    for name in WEIGHT_NAMES:
        p = Path(folder) / sub / name
        if p.is_file():
            return p
    raise g.ModelLoadError(f"{Path(folder).name}: no {sub}/{WEIGHT_NAMES[0]} or {sub}/{WEIGHT_NAMES[1]}; "
                           "this is not a Hunyuan3D 2.1 paint folder (hunyuan3d-paintpbr-v2-1)")


def is_paint_folder(folder: Path) -> bool:
    index = read_json(Path(folder) / "model_index.json") or {}
    return index.get("_class_name") == INDEX_CLASS


UNET_DEFAULTS = {"block_out_channels": [320, 640, 1280, 1280], "attention_head_dim": [5, 10, 20, 20], "cross_attention_dim": 1024,
                 "layers_per_block": 2, "down_block_types": ["CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "DownBlock2D"],
                 "up_block_types": ["UpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D"], "use_linear_projection": True,
                 "norm_num_groups": 32, "norm_eps": 1e-5, "act_fn": "silu", "flip_sin_to_cos": True, "freq_shift": 0, "sample_size": 64,
                 "out_channels": 4}
UNET_KEYS = ("block_out_channels", "attention_head_dim", "cross_attention_dim", "layers_per_block", "down_block_types", "up_block_types",
             "use_linear_projection", "norm_num_groups", "norm_eps", "act_fn", "flip_sin_to_cos", "freq_shift", "sample_size", "out_channels",
             "downsample_padding", "mid_block_scale_factor", "center_input_sample", "only_cross_attention", "dual_cross_attention",
             "upcast_attention")


def unet_config(raw: dict[str, Any] | None, shapes: dict[str, tuple[int, ...]], prefix: str) -> dict[str, Any]:
    """The diffusers UNet2DConditionModel config of one of the two UNets: the folder's config.json for the layer plan, the
    input channels from `conv_in` (12 for the multi-view UNet: noisy latent + normal latent + position latent; 4 for the
    reference UNet)."""
    cfg = {k: v for k, v in (raw or UNET_DEFAULTS).items() if k in UNET_KEYS}
    for k, v in UNET_DEFAULTS.items():
        cfg.setdefault(k, v)
    conv_in = shapes.get(f"{prefix}conv_in.weight")
    if conv_in is None:
        raise g.ModelLoadError(f"the paint UNet file has no {prefix}conv_in.weight")
    cfg["in_channels"] = int(conv_in[1])
    cfg["block_out_channels"] = [int(c) for c in cfg["block_out_channels"]]
    if int(conv_in[0]) != cfg["block_out_channels"][0]:
        raise g.ModelLoadError(f"{prefix}conv_in has {conv_in[0]} channels, the config says {cfg['block_out_channels'][0]}")
    return cfg


def scheduler_config(folder: Path) -> dict[str, Any]:
    raw = read_json(Path(folder) / "scheduler" / "scheduler_config.json") or {}
    return {**SCHEDULER, **{k: v for k, v in raw.items() if k in SCHEDULER}}
