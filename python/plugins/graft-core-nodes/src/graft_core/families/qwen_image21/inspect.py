"""Header-only facts of a Qwen-Image 2.1 transformer file: layout, storage, quant formats, sizes and the variant."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graft_core.families.qwen_image21 import config as C
from graft_core.families.qwen_image21.network import NetConfig, config_from
from graft_core.family.descriptor import FILE_LABELS

PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")
MARKER = "txt_in.text_norm.weight"  # Qwen-Image 2.1 only (Qwen-Image 1.x / 2512 have txt_norm and img_mod per block)
# Keys of the file that are not weights of the network: ComfyUI's per-block attention hint ("comfy_kitchen_int8").
SKIPPED = (".comfy_attention.config",)
_DTYPES = {**FILE_LABELS, "I8": "int8"}


class NotQwenImage21(ValueError):
    pass


@dataclass(frozen=True)
class FileInfo:
    prefix: str
    layout: str  # single_file (fused img_mlp.gate_up) | diffusers (img_mlp.gate_layer + img_mlp.proj)
    storage: str  # bf16 | fp16 | fp8_e4m3fn | int8 | gguf:Q4_K | ... (the block linears' format)
    quant: str | None
    config: NetConfig
    gguf: bool


def network_name(key: str, prefix: str) -> str:
    return key[len(prefix):] if prefix and key.startswith(prefix) else key


def find_prefix(header: dict[str, Any]) -> str:
    for prefix in ("", *PREFIXES):
        if prefix + MARKER in header:
            return prefix
    raise NotQwenImage21("not a Qwen-Image 2.1 transformer (no txt_in.text_norm.weight)")


def detect(header: dict[str, Any], *, gguf: bool = False) -> FileInfo:
    prefix = find_prefix(header)
    names = {network_name(k, prefix): v for k, v in header.items() if k.startswith(prefix) and not k.endswith(SKIPPED)}
    if "transformer_blocks.0.img_mlp.gate_up.weight" in names:
        layout = "single_file"
    elif "transformer_blocks.0.img_mlp.gate_layer.weight" in names:
        layout = "diffusers"
    else:
        raise NotQwenImage21("no img_mlp.gate_up / img_mlp.gate_layer in block 0")
    kinds = Counter(str(getattr(names[k], "dtype", "")) for k in names
                    if k.startswith("transformer_blocks.") and k.endswith(".weight") and len(getattr(names[k], "shape", ())) == 2)
    top = kinds.most_common(1)[0][0] if kinds else "BF16"
    quant = None
    if gguf:
        storage = f"gguf:{top}"
        quant = "gguf"
    elif any(k.endswith(".comfy_quant") for k in names) or any(k.endswith(".weight_scale") for k in names):
        storage = _DTYPES.get(top, top.lower())
        quant = "comfy_quant" if any(k.endswith(".comfy_quant") for k in names) else "scaled"
    else:
        storage = _DTYPES.get(top, top.lower())
    return FileInfo(prefix, layout, storage, quant, config_from(names), gguf)


def inspect(path: str | Path) -> FileInfo:
    from graft_core.loading.state_dict import is_gguf, read_header

    header, _ = read_header(path)
    return detect(header, gguf=is_gguf(Path(path)))


def variant_of(name: str, chosen: str = "auto") -> str:
    """`turbo` when chosen, or when `auto` and the file name says turbo; else `base`."""
    if chosen in ("base", "turbo"):
        return chosen
    return "turbo" if C.TURBO_WORD in name.lower() else "base"
