"""Header-only facts of a Krea 2 transformer file: layout, storage, quant format, sizes and the variant; and the map from
diffusers' names to the original ones the network uses."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graft_core.families.krea2 import config as C
from graft_core.families.krea2.network import NetConfig, config_from
from graft_core.family.descriptor import FILE_LABELS

PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")
MARKERS = {"original": "txtfusion.projector.weight", "diffusers": "text_fusion.projector.weight"}
SKIPPED = (".comfy_attention.config",)  # ComfyUI attention hints, not weights
_DTYPES = {**FILE_LABELS, "I8": "int8"}

# diffusers -> original (the inverse of diffusers' convert_krea2_transformer_checkpoint_to_diffusers).
_PREFIX_NAMES = (
    ("img_in.", "first."), ("time_embed.linear_1.", "tmlp.0."), ("time_embed.linear_2.", "tmlp.2."), ("time_mod_proj.", "tproj.1."),
    ("txt_in.norm.weight", "txtmlp.0.scale"), ("txt_in.linear_1.", "txtmlp.1."), ("txt_in.linear_2.", "txtmlp.3."),
    ("text_fusion.", "txtfusion."), ("transformer_blocks.", "blocks."), ("final_layer.linear.", "last.linear."),
    ("final_layer.norm.weight", "last.norm.scale"), ("final_layer.scale_shift_table", "last.modulation.lin"),
)
_BLOCK_NAMES = (
    (".attn.to_q.", ".attn.wq."), (".attn.to_k.", ".attn.wk."), (".attn.to_v.", ".attn.wv."), (".attn.to_out.0.", ".attn.wo."),
    (".attn.to_gate.", ".attn.gate."), (".attn.norm_q.weight", ".attn.qknorm.qnorm.scale"),
    (".attn.norm_k.weight", ".attn.qknorm.knorm.scale"), (".ff.", ".mlp."), (".norm1.weight", ".prenorm.scale"),
    (".norm2.weight", ".postnorm.scale"), (".scale_shift_table", ".mod.lin"),
)


class NotKrea2(ValueError):
    pass


@dataclass(frozen=True)
class FileInfo:
    prefix: str
    layout: str  # original (krea-ai / ComfyUI single files) | diffusers
    storage: str  # bf16 | fp8_e4m3fn | int8 | gguf:Q4_K | ... (the block linears' format)
    quant: str | None
    config: NetConfig
    gguf: bool


def original_name(key: str) -> str:
    """A diffusers-layout name (prefix stripped) in the original naming."""
    for old, new in _PREFIX_NAMES:
        if key.startswith(old):
            key = new + key[len(old):]
            break
    for old, new in _BLOCK_NAMES:
        key = key.replace(old, new)
    return key


def network_name(key: str, info_prefix: str, layout: str) -> str:
    if info_prefix and key.startswith(info_prefix):
        key = key[len(info_prefix):]
    return original_name(key) if layout == "diffusers" else key


def find_layout(header: dict[str, Any]) -> tuple[str, str]:
    for layout, marker in MARKERS.items():
        for prefix in ("", *PREFIXES):
            if prefix + marker in header:
                return prefix, layout
    raise NotKrea2("not a Krea 2 transformer (no txtfusion.projector.weight)")


def names_of(header: dict[str, Any], prefix: str, layout: str) -> dict[str, Any]:
    """Header entries under the network's (original) names; a diffusers block table [6, D] reads as the flat [6 D]."""
    out = {}
    for key, value in header.items():
        if not key.startswith(prefix) or key.endswith(SKIPPED):
            continue
        name = network_name(key, prefix, layout)
        if layout == "diffusers" and name.startswith("blocks.") and name.endswith(".mod.lin"):
            shape = tuple(getattr(value, "shape", ()))
            value = _Shape((shape[0] * shape[1],) if len(shape) == 2 else shape, getattr(value, "dtype", "BF16"))
        out[name] = value
    return out


@dataclass(frozen=True)
class _Shape:
    shape: tuple[int, ...]
    dtype: str


def detect(header: dict[str, Any], *, gguf: bool = False) -> FileInfo:
    prefix, layout = find_layout(header)
    names = names_of(header, prefix, layout)
    if "blocks.0.attn.gate.weight" not in names:
        raise NotKrea2("no blocks.0.attn.gate (Krea 2's gated attention)")
    kinds = Counter(str(getattr(names[k], "dtype", "")) for k in names
                    if k.startswith("blocks.") and k.endswith(".weight") and len(getattr(names[k], "shape", ())) == 2)
    top = kinds.most_common(1)[0][0] if kinds else "BF16"
    quant = None
    if gguf:
        storage, quant = f"gguf:{top}", "gguf"
    elif any(k.endswith(".comfy_quant") for k in names):
        storage, quant = _DTYPES.get(top, top.lower()), "comfy_quant"
    elif any(k.endswith(".weight_scale") for k in names):
        storage, quant = _DTYPES.get(top, top.lower()), "scaled"
    else:
        storage = _DTYPES.get(top, top.lower())
    return FileInfo(prefix, layout, storage, quant, config_from(names), gguf)


def inspect(path: str | Path) -> FileInfo:
    from graft_core.loading.state_dict import is_gguf, read_header

    header, _ = read_header(path)
    return detect(header, gguf=is_gguf(Path(path)))


def variant_of(name: str, chosen: str = "auto") -> str:
    """`turbo` when chosen, or when `auto` and the file name says turbo; else `raw`."""
    if chosen in ("turbo", "raw"):
        return chosen
    return "turbo" if C.TURBO_WORD in name.lower() else "raw"
