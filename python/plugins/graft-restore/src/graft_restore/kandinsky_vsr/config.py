"""Kandinsky 6.0 VSR 2.0 settings: the shapes of the SR transformer, the latent upscaler bank and the KVAE, read from their
headers, the pi-Flow schedule from the bundle's scheduler config, and the release's fixed values."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

TILE_SIZES = ((512, 512), (512, 768), (768, 512))  # output (h, w) px of the tiles the transformer was trained on
SCALES = {"x2": (2, 1.0), "x2.25": (2, 1.125), "x4": (4, 1.0)}  # name -> (latent upscaler, bilinear pre-upscale of the pixels)
SPATIAL = 16  # KVAE px per latent px
TEMPORAL = 4  # KVAE frames per latent frame (after the first)
LQ_NOISE = 0.7  # the release's lq_noise_scale
OVERLAP = 0.2  # the release's min_overlap of neighbouring tiles
WINDOW = 121  # frames per window: the release's 5 s at 24 fps (1 + 4 x 30)
FRACTAL = 8  # nabla groups 8 x 8 tokens of one latent frame into one attention block of 64
TRANSFORMER = "transformer/diffusion_pytorch_model.safetensors"
UPSCALER = "latent_upscaler/diffusion_pytorch_model.safetensors"
VAE = "vae/diffusion_pytorch_model.safetensors"


def _json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _count(shapes: dict[str, tuple[int, ...]], pattern: str) -> int:
    """How many indices N the names of the form pattern (with N) have."""
    rx = re.compile(re.escape(pattern).replace("N", r"(\d+)"))
    return len({m.group(1) for k in shapes if (m := rx.match(k))})


@dataclass(frozen=True)
class DiTConfig:
    in_dim: int = 64
    out_dim: int = 640
    time_dim: int = 512
    dim: int = 1792
    ff: int = 7168
    blocks: int = 32
    axes_dims: tuple[int, int, int] = (16, 24, 24)
    rope_scale: tuple[float, float, float] = (1.0, 2.0, 2.0)
    threshold: float = 0.8
    window: tuple[int, int, int] = (11, 7, 7)
    lq_noise: float = LQ_NOISE

    @property
    def head_dim(self) -> int:
        return sum(self.axes_dims)

    @property
    def heads(self) -> int:
        return self.dim // self.head_dim

    @property
    def n_grid(self) -> int:
        return self.out_dim // self.in_dim

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> DiTConfig:
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def dit_config(shapes: dict[str, tuple[int, ...]], config: dict[str, Any]) -> DiTConfig:
    """The SR transformer's widths from its header; the RoPE, nabla and noise settings from its config.json (the release's
    own format), else the release's values. A plain flow-matching checkpoint (one prediction per channel) is refused."""
    if "visual_embeddings.in_layer.weight" not in shapes or "visual_transformer_blocks.0.self_attention.to_query.weight" not in shapes:
        raise ValueError("this is not a Kandinsky 6 SR transformer (no visual_embeddings / visual_transformer_blocks)")
    dim, cin = shapes["visual_embeddings.in_layer.weight"]
    if (cin - 1) % 2:
        raise ValueError(f"the transformer takes {cin} channels, not a latent, an anchor latent and an anchor mask (2 x C + 1)")
    in_dim = (cin - 1) // 2
    out_dim = shapes["out_layer.out_layer.weight"][0]
    if out_dim == in_dim or out_dim % in_dim:
        raise ValueError("the transformer is not a pi-Flow distilled checkpoint (it predicts one velocity per channel, not a grid of "
                         "them); only the distilled 2-step releases are supported")
    params = config.get("attention_params", {}).get("512", {})
    sr = config.get("sr_params", {})
    rope = sr.get("scale_factor", {}).get("512", (1.0, 2.0, 2.0))
    axes = tuple(config.get("axes_dims", (16, 24, 24)))
    head = shapes["visual_transformer_blocks.0.self_attention.query_norm.weight"][0]
    if sum(axes) != head:
        raise ValueError(f"the RoPE axes {axes} do not add up to the head size {head}")
    if tuple(config.get("patch_size", (1, 1, 1))) != (1, 1, 1):
        raise ValueError(f"patch size {config.get('patch_size')} is not supported (the release's is 1 x 1 x 1)")
    return DiTConfig(
        in_dim=in_dim, out_dim=out_dim, time_dim=shapes["time_embeddings.timestep_embedder.linear_2.weight"][0], dim=dim,
        ff=shapes["visual_transformer_blocks.0.feed_forward.net.0.proj.weight"][0], blocks=_count(shapes, "visual_transformer_blocks.N."),
        axes_dims=axes, rope_scale=tuple(float(x) for x in rope), threshold=float(params.get("P", 0.8)),
        window=(int(params.get("wT", 11)), int(params.get("wH", 7)), int(params.get("wW", 7))),
        lq_noise=float(sr.get("lq_noise_scale", LQ_NOISE)))


@dataclass(frozen=True)
class PiflowConfig:
    nfe: int = 2
    shift: float = 5.0
    n_grid: int = 10
    eps: float = 1e-6
    final_step: float = 0.5
    substeps: int = 128
    train_steps: int = 1000

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> PiflowConfig:
        return cls(**d)


def piflow_config(config: dict[str, Any]) -> PiflowConfig:
    """The bundle's scheduler/scheduler_config.json (PiflowScheduler), else the 2.0 release's values."""
    if config and config.get("_class_name", "PiflowScheduler") != "PiflowScheduler":
        raise ValueError(f"the scheduler is {config['_class_name']}, not the PiflowScheduler of the distilled releases")
    d = PiflowConfig()
    return PiflowConfig(nfe=int(config.get("nfe", d.nfe)), shift=float(config.get("shift", d.shift)), n_grid=int(config.get("n_grid", d.n_grid)),
                        eps=float(config.get("eps", d.eps)), final_step=float(config.get("final_step_size_scale", d.final_step)),
                        substeps=int(config.get("num_policy_substeps", d.substeps)),
                        train_steps=int(config.get("num_train_timesteps", d.train_steps)))


@dataclass(frozen=True)
class UpscalerConfig:
    scales: tuple[int, ...] = (2, 4)  # the scale of each model of the bank, in file order
    in_ch: int = 64
    widths: tuple[int, int, int] = (2048, 1024, 512)
    pre: int = 5
    mid: int = 3
    post: int = 3
    adapter: int = 2
    scaling: float = 0.910344004631042

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> UpscalerConfig:
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def upscaler_config(shapes: dict[str, tuple[int, ...]], config: dict[str, Any]) -> UpscalerConfig:
    """The bank's models from the header: a model with an x2_branch is the x2 one, a model with pre_blocks the x4 one."""
    n = _count(shapes, "_models.N.")
    if not n:
        raise ValueError("this is not a Kandinsky 6 latent upscaler bank (no _models)")
    scales, x2, x4 = [], None, None
    for i in range(n):
        if f"_models.{i}.x2_branch.output_proj.conv.weight" in shapes:
            scales.append(2)
            x2 = i
        elif f"_models.{i}.output_proj.conv.weight" in shapes and f"_models.{i}.pre_blocks.0.conv1.weight" in shapes:
            scales.append(4)
            x4 = i
        else:
            raise ValueError(f"model {i} of the latent upscaler bank is neither the x2 nor the x4 one")
    p = f"_models.{x4 if x4 is not None else x2}."
    w1, cin = shapes[p + ("input_proj.0.weight" if x4 is not None else "mid_input_proj.0.weight")][:2]
    if x4 is not None:
        w2 = shapes[p + "mid_blocks.0.conv1.weight"][0]
        w3 = shapes[p + "post_blocks.0.conv1.weight"][0]
    else:
        w2 = shapes[p + "x2_branch.mid_blocks.0.conv1.weight"][0]
        w3 = shapes[p + "x2_branch.blocks.0.conv1.weight"][0]
    return UpscalerConfig(
        scales=tuple(scales), in_ch=cin, widths=(w1, w2, w3), pre=_count(shapes, f"_models.{x4}.pre_blocks.N.") if x4 is not None else 0,
        mid=_count(shapes, p + ("mid_blocks.N." if x4 is not None else "x2_branch.mid_blocks.N.")),
        post=_count(shapes, p + ("post_blocks.N." if x4 is not None else "x2_branch.blocks.N.")),
        adapter=_count(shapes, f"_models.{x2}.x2_branch.adapter.N.") if x2 is not None else 0,
        scaling=float(config.get("scaling_factor", UpscalerConfig.scaling)))


@dataclass(frozen=True)
class KVAEConfig:
    latent: int = 64
    enc: tuple[int, ...] = (16, 128, 256, 512, 1024)
    dec: tuple[int, ...] = (16, 256, 512, 1024, 2048)
    layers: int = 2
    enc_time: tuple[int, ...] = (1, 2)  # encoder levels whose downsample also halves time
    dec_time: tuple[int, ...] = (2, 3)  # decoder levels whose upsample also doubles time
    scaling: float = 0.910344004631042

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> KVAEConfig:
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def kvae_config(shapes: dict[str, tuple[int, ...]], config: dict[str, Any]) -> KVAEConfig:
    """The KVAE's widths and its time-compressing levels from the header, the latent scaling from vae/config.json."""
    if "decoder.conv_in.conv.weight" not in shapes or "encoder.conv_in.conv.weight" not in shapes:
        raise ValueError("this is not the Kandinsky 6 video KVAE (no encoder.conv_in.conv / decoder.conv_in.conv)")
    levels = _count(shapes, "encoder.down.N.")
    enc = tuple(shapes[f"encoder.down.{i}.block.0.conv1.conv.weight"][0] for i in range(levels))
    dec = tuple(shapes[f"decoder.up.{i}.block.0.conv1.conv.weight"][0] for i in range(levels))
    time_enc = tuple(i for i in range(levels) if f"encoder.down.{i}.downsample.temporal_conv.0.conv.weight" in shapes)
    time_dec = tuple(i for i in range(levels) if f"decoder.up.{i}.upsample.temporal_conv.conv.weight" in shapes)
    if 2 ** len(time_enc) != TEMPORAL or 2 ** len(time_dec) != TEMPORAL or 2 ** (levels - 1) != SPATIAL:
        raise ValueError(f"the KVAE compresses {2 ** (levels - 1)}x in space and {2 ** len(time_enc)}x in time, not 16x and 4x")
    return KVAEConfig(latent=shapes["decoder.conv_in.conv.weight"][1], enc=enc, dec=dec, layers=_count(shapes, "encoder.down.0.block.N."),
                      enc_time=time_enc, dec_time=time_dec, scaling=float(config.get("scaling_factor", KVAEConfig.scaling)))
