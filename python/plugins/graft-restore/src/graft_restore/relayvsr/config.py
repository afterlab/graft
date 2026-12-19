"""RelayVSR files: what a header holds and the configs built from it.

Two files make one model. The reference model ("wan") is Wan 2.2 TI2V-5B adapted for super-resolution: a low-quality
projection (`lq_proj_in`) adds the low-resolution frame to the patch tokens, it denoises one latent frame in one step
against a fixed prompt embedding stored in the file, with causal attention over the last few reference frames and a
local spatial window. The decoder ("flash") is a small grouped-query transformer that reconstructs every frame from the
low-resolution frame, its predecessor and the two reference latents at the ends of its window. Both files carry the
release's JSON config in their metadata; the configs here are read from the shapes and take the metadata for the values
shapes cannot give (windows, x2 or x4). Repackaged files (Comfy-Org/RelayVSR) use the original Wan names; the release's
own files (kopper/RelayVSR, lightx2v/RelayVSR_X2) use diffusers names, mapped by `to_original`.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any

PROMPT = "positive_conditioning"
WAN_MARKERS = ("lq_proj_in.conv1.weight", "lq_proj.conv1.weight")
FLASH_MARKERS = ("backbone.blocks.0.attention.condition_key.weight", "lr_encoder.layers.0.weight", "residual_projection.weight")


def _shape(header: dict[str, Any], key: str) -> tuple[int, ...]:
    v = header[key]
    return tuple(getattr(v, "shape", v))


def _meta_config(meta: dict[str, Any] | None) -> dict[str, Any]:
    try:
        return json.loads((meta or {}).get("config") or "{}")
    except (TypeError, ValueError):
        return {}


def _scale_from_meta(meta: dict[str, Any] | None) -> int | None:
    cfg = _meta_config(meta)
    if cfg.get("upscale_factor") in (2, 4):
        return int(cfg["upscale_factor"])
    fmt = str((meta or {}).get("format") or "")
    if fmt.startswith("relayvsr-") and "-x2-" in fmt:
        return 2
    if fmt.startswith("refvsr-"):
        return 4
    return None


def is_wan(header: dict[str, Any]) -> bool:
    return any(k in header for k in WAN_MARKERS) and "patch_embedding.weight" in header


def is_flash(header: dict[str, Any]) -> bool:
    return all(k in header for k in FLASH_MARKERS)


# ---------------------------------------------------------------------------------------------------- diffusers -> original

_RENAMES = (
    (r"^blocks\.(\d+)\.attn1\.to_out\.0\.", r"blocks.\1.self_attn.o."),
    (r"^blocks\.(\d+)\.attn2\.to_out\.0\.", r"blocks.\1.cross_attn.o."),
    (r"^blocks\.(\d+)\.attn1\.to_([qkv])\.", r"blocks.\1.self_attn.\2."),
    (r"^blocks\.(\d+)\.attn2\.to_([qkv])\.", r"blocks.\1.cross_attn.\2."),
    (r"^blocks\.(\d+)\.attn1\.norm_([qk])\.", r"blocks.\1.self_attn.norm_\2."),
    (r"^blocks\.(\d+)\.attn2\.norm_([qk])\.", r"blocks.\1.cross_attn.norm_\2."),
    (r"^blocks\.(\d+)\.norm2\.", r"blocks.\1.norm3."),
    (r"^blocks\.(\d+)\.ffn\.net\.0\.proj\.", r"blocks.\1.ffn.0."),
    (r"^blocks\.(\d+)\.ffn\.net\.2\.", r"blocks.\1.ffn.2."),
    (r"^blocks\.(\d+)\.scale_shift_table$", r"blocks.\1.modulation"),
    (r"^condition_embedder\.text_embedder\.linear_1\.", "text_embedding.0."),
    (r"^condition_embedder\.text_embedder\.linear_2\.", "text_embedding.2."),
    (r"^condition_embedder\.time_embedder\.linear_1\.", "time_embedding.0."),
    (r"^condition_embedder\.time_embedder\.linear_2\.", "time_embedding.2."),
    (r"^condition_embedder\.time_proj\.", "time_projection.1."),
    (r"^proj_out\.", "head.head."),
    (r"^scale_shift_table$", "head.modulation"),
    (r"^lq_proj\.out_proj\.", "lq_proj_in.linear."),
    (r"^lq_proj\.", "lq_proj_in."),
    (r"^prompt_embeds$", PROMPT),
)
_COMPILED = [(re.compile(a), b) for a, b in _RENAMES]


def original_name(key: str) -> str:
    for pattern, repl in _COMPILED:
        new, n = pattern.subn(repl, key)
        if n:
            return new
    return key


def to_original(header: dict[str, Any]) -> dict[str, str]:
    """file name -> network name (identity for the repackaged files)."""
    if "lq_proj_in.conv1.weight" in header:
        return {k: k for k in header}
    return {k: original_name(k) for k in header}


# ------------------------------------------------------------------------------------------------------------------ configs


@dataclass(frozen=True)
class WanConfig:
    dim: int = 3072
    heads: int = 24
    layers: int = 30
    ffn: int = 14336
    in_channels: int = 48
    out_channels: int = 48
    patch: tuple[int, int, int] = (1, 2, 2)
    text_dim: int = 4096
    freq_dim: int = 256
    lq_in: int = 768
    lq_hidden1: int = 768
    lq_hidden2: int = 3072
    window: tuple[int, int] = (22, 40)  # spatial self-attention window in tokens (rows, columns)
    context: int = 4  # reference frames in the causal KV cache
    training_frames: int = 8  # temporal RoPE positions are relative to max(0, frame - training_frames + 1)
    rope_max: int = 1024
    eps: float = 1e-6
    scale: int = 4

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads

    @property
    def lq_patch(self) -> int:
        """Pixel-unshuffle factor of the low-quality projection (16 at x4 on the 4x-upsampled frame, 8 at x2 on the frame)."""
        return round((self.lq_in // 3) ** 0.5)

    @property
    def stride(self) -> int:
        """Low-resolution pixels per token row / column (8 at x4, 16 at x2); inputs are padded to it."""
        return 2 * 16 // self.scale

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> WanConfig:
        return cls(**{**data, "patch": tuple(data["patch"]), "window": tuple(data["window"])})


def wan_config(header: dict[str, Any], meta: dict[str, Any] | None = None) -> WanConfig:
    names = to_original(header)
    by = {v: k for k, v in names.items()}

    def shape(name: str) -> tuple[int, ...]:
        return _shape(header, by[name])

    pe = shape("patch_embedding.weight")
    dim, cin, patch = pe[0], pe[1], tuple(pe[2:])
    layers = 1 + max(int(m.group(1)) for k in names.values() if (m := re.match(r"blocks\.(\d+)\.", k)))
    meta_cfg = _meta_config(meta)
    heads = int(meta_cfg.get("num_attention_heads") or dim // 128)
    lq1 = shape("lq_proj_in.conv1.weight")
    lq2 = shape("lq_proj_in.conv2.weight")
    lq_in = lq1[1]
    patch_px = round((lq_in // 3) ** 0.5)
    scale = _scale_from_meta(meta) or {16: 4, 8: 2}.get(patch_px)
    if scale not in (2, 4) or 3 * patch_px * patch_px != lq_in:
        raise ValueError(f"unknown RelayVSR low-quality projection ({lq_in} input channels)")
    head = shape("head.head.weight")
    rope = meta_cfg.get("temporal_rope") or {}
    return WanConfig(dim=dim, heads=heads, layers=layers, ffn=shape("blocks.0.ffn.0.weight")[0], in_channels=cin,
                     out_channels=head[0] // (patch[0] * patch[1] * patch[2]), patch=patch, text_dim=shape("text_embedding.0.weight")[1],
                     freq_dim=shape("time_embedding.0.weight")[1], lq_in=lq_in, lq_hidden1=lq1[0], lq_hidden2=lq2[0],
                     window=tuple(meta_cfg.get("spatial_window_size") or (22, 40)), context=int(meta_cfg.get("temporal_context_frames") or 4),
                     training_frames=int(rope.get("training_frames", 8)), rope_max=int(meta_cfg.get("rope_max_seq_len") or 1024),
                     eps=float(meta_cfg.get("eps") or 1e-6), scale=scale)


@dataclass(frozen=True)
class FlashConfig:
    dim: int = 512
    depth: int = 10
    heads: int = 8
    kv_heads: int = 2
    hidden: int = 1408
    encoder: tuple[int, int, int] = (64, 128, 128)
    condition_channels: int = 48
    head_dim_out: int = 1024  # spatial head width
    shuffle: int = 16  # pixel-shuffle factor of the output head (3 * shuffle^2 channels)
    video_window: tuple[int, int] = (24, 24)
    start_window: tuple[int, int] = (48, 48)
    end_window: tuple[int, int] = (48, 48)
    condition_window: tuple[int, int] = (48, 48)
    history: int = 2  # frames the video attention sees: the current one and its predecessors
    eps: float = 1e-5
    rope_theta: float = 10000.0
    scale: int = 4

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads

    @property
    def downsample(self) -> int:
        """Low-resolution pixels per token (4 at x4, 8 at x2)."""
        return self.shuffle // self.scale

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> FlashConfig:
        tup = ("encoder", "video_window", "start_window", "end_window", "condition_window")
        return cls(**{k: (tuple(v) if k in tup else v) for k, v in data.items()})


def flash_config(header: dict[str, Any], meta: dict[str, Any] | None = None, *, name: str = "") -> FlashConfig:
    dim = _shape(header, "lr_encoder.norm.weight")[0]
    depth = 1 + max(int(m.group(1)) for k in header if (m := re.match(r"backbone\.blocks\.(\d+)\.", k)))
    head_dim = 64  # the release's 3-D RoPE: 16 temporal + 24 + 24 spatial channels
    out = _shape(header, "residual_projection.weight")
    shuffle = round((out[0] // 3) ** 0.5)
    cfg = _meta_config(meta)
    scale = _scale_from_meta(meta)
    if scale is None:
        scale = 2 if re.search(r"(^|[^0-9])x2([^0-9]|$)", name.lower()) else 4
    spatial = cfg.get("spatial_attention") or {}
    return FlashConfig(dim=dim, depth=depth, heads=dim // head_dim, kv_heads=_shape(header, "backbone.blocks.0.attention.key.weight")[0] // head_dim,
                       hidden=_shape(header, "backbone.blocks.0.feed_forward.down.weight")[1],
                       encoder=tuple(_shape(header, f"lr_encoder.layers.{i}.weight")[0] for i in (0, 2, 4)),
                       condition_channels=_shape(header, "condition_encoder.projection.weight")[1],
                       head_dim_out=_shape(header, "spatial_head.0.weight")[0], shuffle=shuffle,
                       video_window=tuple(spatial.get("video_window_size") or (24, 24)),
                       start_window=tuple(spatial.get("start_condition_window_size") or (48, 48)),
                       end_window=tuple(spatial.get("end_condition_window_size") or (48, 48)),
                       condition_window=tuple(spatial.get("condition_self_window_size") or (48, 48)),
                       history=int(cfg.get("window_size") or 2), eps=float(cfg.get("norm_eps") or 1e-5),
                       rope_theta=float(cfg.get("rope_theta") or 10000.0), scale=scale)
