"""Header-only facts of a Qwen-Image transformer file: prefix, storage, quant format and sizes."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graft_core.families.qwen_image.network import NetConfig, config_from

PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")
MARKERS = ("txt_norm.weight", "transformer_blocks.0.txt_mod.1.weight")  # Qwen-Image 1.x / 2512 / Edit / Layered
NOT_OURS = "txt_in.text_norm.weight"  # Qwen-Image 2.1 (families/qwen_image21)
# Keys of a file that are not weights of the network (ComfyUI's per-layer attention hint; the Edit 2511 marker).
ZERO_COND_MARKER = "__index_timestep_zero__"  # Edit 2511 files (zero_cond_t: the reference tokens modulated at t = 0)
SKIPPED = (".comfy_attention.config", ZERO_COND_MARKER)
_DTYPES = {"BF16": "bf16", "F16": "fp16", "F32": "fp32", "F8_E4M3": "fp8_e4m3fn", "F8_E5M2": "fp8_e5m2", "I8": "int8"}


class NotQwenImage(ValueError):
    pass


@dataclass(frozen=True)
class FileInfo:
    prefix: str
    storage: str  # bf16 | fp16 | fp8_e4m3fn | int8 | gguf:Q4_K | ... (the block linears' most common format)
    quant: str | None  # None | gguf | comfy_quant | scaled
    config: NetConfig
    gguf: bool


def network_name(key: str, prefix: str) -> str:
    return key[len(prefix):] if prefix and key.startswith(prefix) else key


def find_prefix(header: dict[str, Any]) -> str:
    for prefix in ("", *PREFIXES):
        if all(prefix + m in header for m in MARKERS):
            if prefix + NOT_OURS in header:
                raise NotQwenImage("a Qwen-Image 2.1 transformer: load it with Load Qwen-Image 2.1 model")
            return prefix
    raise NotQwenImage("not a Qwen-Image transformer (no txt_norm.weight / transformer_blocks.0.txt_mod.1.weight)")


def detect(header: dict[str, Any], *, gguf: bool = False) -> FileInfo:
    prefix = find_prefix(header)
    names = {network_name(k, prefix): v for k, v in header.items() if k.startswith(prefix) and not k.endswith(SKIPPED)}
    kinds = Counter(str(getattr(names[k], "dtype", "")) for k in names
                    if k.startswith("transformer_blocks.") and k.endswith(".weight") and len(getattr(names[k], "shape", ())) == 2)
    top = kinds.most_common(1)[0][0] if kinds else "BF16"
    quant = None
    if gguf:
        storage, quant = f"gguf:{top}", "gguf"
    else:
        storage = _DTYPES.get(top, top.lower())
        if any(k.endswith(".comfy_quant") for k in names):
            quant = "comfy_quant"
        elif any(k.endswith((".weight_scale", ".scale_weight")) for k in names):
            quant = "scaled"
    marker = {"zero_cond_t": True} if any(k.endswith(ZERO_COND_MARKER) for k in header) else {}  # dropped from names above
    return FileInfo(prefix, storage, quant, config_from(names, **marker), gguf)


def inspect(path: str | Path) -> FileInfo:
    from graft_core.loading.state_dict import is_gguf, read_header

    header, _ = read_header(path)
    return detect(header, gguf=is_gguf(Path(path)))
