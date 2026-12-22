"""Header-only facts of an Ideogram 4.6 transformer file: prefix, storage, quant format and sizes.

The single-file release (ComfyUI layout: `attention.qkv` / `attention.o`, bare names or a `model.diffusion_model.` /
`diffusion_model.` prefix) loads: its int8 ConvRot file and its bf16 file, and the other formats the quant interface reads.
diffusers' split layout and Ideogram 4 files (no reference projection) are refused with a sentence."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graft_core.families.ideogram46.network import NetConfig, config_from
from graft_core.family.descriptor import FILE_LABELS

PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")
MARKER = "llm_cond_proj.weight"
FUSED = "layers.0.attention.qkv.weight"
SPLIT = "layers.0.attention.to_q.weight"
# Keys of the file that are not weights of the network: ComfyUI's per-block attention hint.
SKIPPED = (".comfy_attention.config",)
_DTYPES = {**FILE_LABELS, "I8": "int8"}


class NotIdeogram46(ValueError):
    pass


@dataclass(frozen=True)
class FileInfo:
    prefix: str
    storage: str  # bf16 | fp16 | fp8_e4m3fn | int8 | ... (the block linears' format)
    quant: str | None
    config: NetConfig


def network_name(key: str, prefix: str) -> str:
    return key[len(prefix):] if prefix and key.startswith(prefix) else key


def find_prefix(header: dict[str, Any]) -> str:
    for prefix in ("", *PREFIXES):
        if prefix + MARKER in header and prefix + "embed_image_indicator.weight" in header:
            return prefix
    raise NotIdeogram46("not an Ideogram 4.6 transformer (no llm_cond_proj and embed_image_indicator)")


def detect(header: dict[str, Any]) -> FileInfo:
    prefix = find_prefix(header)
    names = {network_name(k, prefix): v for k, v in header.items() if k.startswith(prefix) and not k.endswith(SKIPPED)}
    if SPLIT in names:
        raise NotIdeogram46("a diffusers-layout Ideogram 4.6 transformer (attention.to_q / to_k / to_v): load the single-file "
                            "release (ideogram_4.6_int8_convrot or ideogram_4.6_bf16), which holds q, k and v in attention.qkv")
    if FUSED not in names:
        raise NotIdeogram46("no layers.0.attention.qkv: not the single-file Ideogram 4.6 layout")
    if "ref_latent_proj.weight" not in names:
        raise NotIdeogram46("an Ideogram 4 transformer (no ref_latent_proj): this loader takes Ideogram 4.6 dev")
    kinds = Counter(str(getattr(names[k], "dtype", "")) for k in names
                    if k.startswith("layers.") and k.endswith(".weight") and len(getattr(names[k], "shape", ())) == 2)
    top = kinds.most_common(1)[0][0] if kinds else "BF16"
    storage = _DTYPES.get(top, top.lower())
    quant = None
    if any(k.endswith(".comfy_quant") for k in names):
        quant = "comfy_quant"
    elif any(k.endswith(".weight_scale") for k in names):
        quant = "scaled"
    return FileInfo(prefix, storage, quant, config_from(names))


def inspect(path: str | Path) -> FileInfo:
    from graft_core.loading.state_dict import read_header

    header, _ = read_header(path)
    return detect(header)
