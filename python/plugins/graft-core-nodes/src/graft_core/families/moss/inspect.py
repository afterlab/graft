"""Header-only facts of a MOSS-Image diffusion model file: key prefix, layout, config from shapes, storage, variant.

Layouts: the Comfy-Org single files (fused `layers.N.proj.qkv`, bf16 or int8 / ConvRot, Kromoss in the same form), optionally
under `model.diffusion_model.` / `diffusion_model.`, and the vendor's own names with split `proj.q` / `proj.k` / `proj.v`
(a merged copy of the diffusers `transformer/` shards; plain float tensors, fused on load). `rope.bands` (derived constants)
and `comfy_attention.config` (attention hints) are ignored. Base, SFT and Kromoss have identical shapes; the variant is
read from the file name for the log and the defaults only.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graft_core.families.moss.network import MossConfig

PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.", "")
PROBE = "shared_block_modulation.weight"
_IGNORED = re.compile(r"(^|\.)rope\.bands$|\.comfy_attention\.config$")
_SPLIT = re.compile(r"^(layers\.\d+\.proj)\.([qkv])\.weight$")
_FORMATS = {"F8_E4M3": "fp8_e4m3fn", "F8_E5M2": "fp8_e5m2", "BF16": "bf16", "F16": "fp16", "F32": "fp32", "I8": "int8", "U8": "uint8"}


class NotMoss(ValueError):
    """The file is not a MOSS-Image diffusion model."""


@dataclass(frozen=True)
class MossFileInfo:
    prefix: str
    config: MossConfig
    layout: str  # "fused" (Comfy-Org) | "split" (vendor names)
    storage: str  # dominant format of the block weights
    variant: str  # "sft" | "base" | "kromoss" | "unknown"


def prefix_of(keys) -> str:
    keys = list(keys)
    for p in PREFIXES:
        if (p + PROBE) in keys:
            return p
    return ""


def is_ignored(key: str) -> bool:
    return bool(_IGNORED.search(key))


def _shape(info: Any) -> tuple[int, ...]:
    shape = getattr(info, "shape", info)
    return tuple(int(d) for d in shape)


def fused_shapes(shapes: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    """Shapes under the fused names (split q/k/v counted as one `proj.qkv`)."""
    out: dict[str, tuple[int, ...]] = {}
    for key, value in shapes.items():
        shape = _shape(value)
        m = _SPLIT.match(key)
        if m:
            fused = f"{m.group(1)}.qkv.weight"
            out[fused] = (out.get(fused, (0, shape[1]))[0] + shape[0], shape[1])
        else:
            out[key] = shape
    return out


def config_from_shapes(shapes: Mapping[str, Any]) -> MossConfig:
    """The network config from the (prefix-free, fused) shapes; only the time width and the RoPE base are fixed."""
    s = {k: _shape(v) for k, v in shapes.items()}

    def need(key: str) -> tuple[int, ...]:
        if key not in s:
            raise NotMoss(f"no {key}: not a MOSS-Image DiT")
        return s[key]

    dim, latent = need("video_embedder.weight")
    head_dim = need("layers.0.q_norm.weight")[0]
    layers = 1 + max(int(m.group(1)) for k in s if (m := re.match(r"layers\.(\d+)\.", k)))
    text_blocks = 1 + max((int(m.group(1)) for k in s if (m := re.match(r"text_embedder\.blocks\.(\d+)\.", k))), default=-1)
    ffn = need("layers.0.proj.ffn_up_gate.weight")[0] // 2
    if need("layers.0.proj.qkv.weight")[0] != 3 * dim or need("final_linear_video.weight")[0] != latent:
        raise NotMoss("the block or output shapes do not match a MOSS-Image DiT")
    return MossConfig(dim=dim, ffn=ffn, heads=dim // head_dim, layers=layers, text_dim=need("text_embedder.proj.weight")[1],
                      text_blocks=max(text_blocks, 0), freq_dim=need("time_embedding.0.weight")[1], latent_channels=latent)


def variant_of(name: str) -> str:
    low = Path(name).stem.lower()
    for word in ("kromoss", "base", "sft"):
        if word in low:
            return word
    return "unknown"


def inspect_header(header: Mapping[str, Any], name: str = "", metadata: Mapping[str, Any] | None = None, path=None) -> MossFileInfo:
    prefix = prefix_of(header)
    table = {k[len(prefix):]: v for k, v in header.items() if k.startswith(prefix) and not is_ignored(k[len(prefix):])}
    if PROBE not in table or "video_head_modulation.weight" not in table:
        raise NotMoss("no shared_block_modulation / video_head_modulation: not a MOSS-Image diffusion model")
    layout = "split" if any(_SPLIT.match(k) for k in table) else "fused"
    cfg = config_from_shapes(fused_shapes(table))
    if cfg.latent_channels != 128:
        raise NotMoss(f"{cfg.latent_channels} latent channels; MOSS-Image works on the 128-channel FLUX.2 latent")
    weights = Counter(_FORMATS.get(str(getattr(v, "dtype", "")), str(getattr(v, "dtype", "")).lower()) for k, v in table.items()
                      if k.startswith("layers.") and k.endswith(".weight") and len(_shape(v)) == 2)
    storage = weights.most_common(1)[0][0] if weights else "unknown"
    if storage in ("int8", "uint8") and path is not None:  # name it by the format the quant reader detects
        try:
            from graft_core.components.quant import detect_scheme, read_layer_configs
            from graft_core.components.quant.detect import SKIPPED_SUFFIXES

            configs = read_layer_configs(path)[0] if any(k.endswith(SKIPPED_SUFFIXES) for k in header) else {}
            fmts = Counter(s.fmt for k, s in detect_scheme(header, metadata or {}, configs=configs).items()
                           if k.startswith(prefix + "layers.") and k.endswith(".weight"))
            storage = fmts.most_common(1)[0][0] if fmts else storage
        except Exception:  # noqa: BLE001 - the label only; loading reports the real error
            pass
    return MossFileInfo(prefix, cfg, layout, storage, variant_of(name))


def inspect_file(path: str | Path) -> MossFileInfo:
    from graft_core.loading.state_dict import read_header

    header, metadata = read_header(path)
    return inspect_header(header, Path(path).name, metadata, path)
