"""Kandinsky ImageSR 2.0 and Flash: the network's shape from a folder's header and config, and the release's fixed tables.

Both models are the Kandinsky 5 visual DiT with the text path removed: the zero-text cross-attention output and the block
modulation are baked per timestep into tables (`xattn_bias_table`, `visual_modulation_table`, `time_embed_table`), so only
the 26 timesteps of `BAKED_TIMESTEPS` can run. 2.0 has 50 equal blocks; Flash (`flash_layout` in its config) 47 blocks of
their own widths, packed q/k/v, a bridge after block 35 and 31 x 31-token neighbourhood attention.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# kandinskylab/Kandinsky-ImageSR-2.0 transformer/config.json (the Flash bundle has the same).
BAKED_TIMESTEPS = (0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207,
                   0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38)
# src/kandinsky_image_sr/pipeline.py: creativity 0..8 -> t per scale. Only a bundle whose model_index.json records 0.025 as its
# x1 default (the first x1 release) takes the first x1 table, as the release does; the published bundles record 0.05.
LEGACY_X1 = (0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.10)
CREATIVITY = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
SCALES = (1, 2, 4)
TILE = 1024  # 2.0's tiles in output px (its tables were baked for 128 x 128 latents)
OVERLAP = 0.25
FLASH_BLOCKS, BRIDGE_AT = 47, 35
WINDOW = 31  # Flash's neighbourhood in tokens
MIN_SIDE = 496  # Flash pads its input to at least 31 tokens per side
LATENT, PATCH, SPATIAL = 16, 2, 8
WEIGHTS = "transformer/diffusion_pytorch_model.safetensors"
_BLOCK = re.compile(r"^visual_transformer_blocks\.(\d+)\.")


@dataclass
class SRConfig:
    dim: int
    time_dim: int
    heads: list[int]
    ff: list[int]
    axes_dims: tuple[int, int, int] = (32, 48, 48)
    flash: bool = False
    timesteps: tuple[float, ...] = BAKED_TIMESTEPS
    x1_legacy: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def head_dim(self) -> int:
        return sum(self.axes_dims)

    @property
    def blocks(self) -> int:
        return len(self.heads)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> SRConfig:
        data = dict(data)
        data["axes_dims"] = tuple(data["axes_dims"])
        data["timesteps"] = tuple(data["timesteps"])
        return cls(**data)


def weights_file(folder: Path) -> Path:
    """The transformer's safetensors file of a bundle folder (or of its transformer/ folder)."""
    for candidate in (folder / WEIGHTS, folder / "diffusion_pytorch_model.safetensors"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"{folder.name} has no {WEIGHTS}")


def _json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, ValueError):
        return {}


def config_of(shapes: dict[str, tuple[int, ...]], transformer: dict[str, Any] | None = None, pipeline: dict[str, Any] | None = None) -> SRConfig:
    """The network from its tensor shapes; the folder's transformer/config.json (`transformer`) gives the rotary axes and the
    baked timesteps, model_index.json (`pipeline`) the x1 table. Raises ValueError for another layout."""
    transformer, pipeline = transformer or {}, pipeline or {}
    if "time_embed_table" not in shapes or "visual_embeddings.in_layer.weight" not in shapes:
        raise ValueError("not a Kandinsky ImageSR transformer with baked tables (no time_embed_table / visual_embeddings)")
    if "visual_transformer_blocks.0.visual_modulation_table" not in shapes:
        raise ValueError("this ImageSR transformer computes its modulation instead of reading the baked table; use the published bundle")
    count = 1 + max(int(m.group(1)) for k in shapes if (m := _BLOCK.match(k)))
    dim, patch_in = shapes["visual_embeddings.in_layer.weight"]
    if patch_in != LATENT * PATCH * PATCH:
        raise ValueError(f"the patch embedding takes {patch_in} values; ImageSR takes {LATENT * PATCH * PATCH} (16-channel latents, 2 x 2)")
    axes = tuple(int(a) for a in transformer.get("axes_dims", (32, 48, 48)))
    head = sum(axes)
    flash = "bridge.weight" in shapes
    heads, ff = [], []
    for i in range(count):
        p = f"visual_transformer_blocks.{i}."
        if flash:
            heads.append(shapes[p + "self_attention.qkv.weight"][0] // (3 * head))
        else:
            heads.append(shapes[p + "self_attention.to_query.weight"][0] // head)
        ff.append(shapes[p + "feed_forward.in_layer.weight"][0])
    if flash and count != FLASH_BLOCKS:
        raise ValueError(f"a Flash transformer has {FLASH_BLOCKS} blocks, this one {count}")
    timesteps = tuple(float(t) for t in transformer.get("baked_timesteps", BAKED_TIMESTEPS))
    rows = shapes["time_embed_table"][0]
    if rows != len(timesteps):
        raise ValueError(f"the tables hold {rows} timesteps, the config names {len(timesteps)}")
    x1 = (pipeline.get("one_step_t_by_factor") or {}).get("1")
    return SRConfig(dim=dim, time_dim=shapes["time_embed_table"][1], heads=heads, ff=ff, axes_dims=axes, flash=flash, timesteps=timesteps,
                    x1_legacy=x1 is not None and abs(float(x1) - LEGACY_X1[4]) < 1e-9)


def folder_config(folder: Path, shapes: dict[str, tuple[int, ...]]) -> SRConfig:
    """`config_of` with the folder's own config files (a transformer/ folder alone has no model_index.json)."""
    root = folder if (folder / "transformer").is_dir() else folder.parent
    return config_of(shapes, _json(root / "transformer" / "config.json") or _json(folder / "config.json"), _json(root / "model_index.json"))


def timestep(cfg: SRConfig, scale: int, creativity: int) -> tuple[float, int]:
    """The release's t for a scale and creativity level, and its row in the baked tables."""
    if scale not in SCALES:
        raise ValueError(f"Kandinsky ImageSR upscales x1, x2 or x4, not x{scale}")
    if not 0 <= creativity <= 8:
        raise ValueError(f"creativity is a level from 0 to 8, not {creativity}")
    table = LEGACY_X1 if scale == 1 and cfg.x1_legacy else CREATIVITY[scale]
    t = table[creativity]
    rows = [i for i, v in enumerate(cfg.timesteps) if abs(v - t) <= 1e-6]
    if not rows:
        raise ValueError(f"t = {t} is not among the {len(cfg.timesteps)} timesteps this model was baked for")
    return t, rows[0]
