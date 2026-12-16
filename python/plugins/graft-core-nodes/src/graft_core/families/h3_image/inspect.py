"""Header-only facts of a MiniMax H3-Image transformer file: prefix, storage, quant format, sizes, the PDD sigma grid."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graft_core.families.h3_image import config as C
from graft_core.families.minimax_dit.network import SKIPPED, NetConfig, config_from

PREFIXES = ("", "model.diffusion_model.", "diffusion_model.")
MARKER = "final_layer.video_out.weight"
_DTYPES = {"BF16": "bf16", "F16": "fp16", "F32": "fp32", "F8_E4M3": "fp8_e4m3fn", "F8_E5M2": "fp8_e5m2", "I8": "int8"}


class NotH3Image(ValueError):
    pass


@dataclass(frozen=True)
class FileInfo:
    prefix: str
    storage: str  # bf16 | int8 | ... | gguf:Q4_K (the block linears' format)
    quant: str | None  # comfy_quant | scaled | gguf | None
    config: NetConfig
    gguf: bool
    sigmas: tuple[float, ...]


def find_prefix(header: dict[str, Any]) -> str:
    for prefix in PREFIXES:
        if prefix + MARKER in header and prefix + "video_patch_proj.weight" in header:
            return prefix
    raise NotH3Image("not a MiniMax DiT file (no final_layer.video_out / video_patch_proj)")


def names_of(header: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {k[len(prefix):]: v for k, v in header.items() if k.startswith(prefix) and not k.endswith(SKIPPED)}


def _quant_format(header: dict[str, Any]) -> str | None:
    """The most common quantised format of the file's layers (w4a8, int8, ...), or None when it cannot be read."""
    try:
        from graft_core.components.quant import detect_scheme

        formats = Counter(s.fmt for k, s in detect_scheme(header, None).items() if s.source != "dtype" and ".blocks." in f".{k}")
    except Exception:  # noqa: BLE001 - the label only; the loader reports real problems
        return None
    return formats.most_common(1)[0][0] if formats else None


def _sigmas(meta: dict[str, Any] | None) -> tuple[float, ...]:
    """The file's PDD grid (metadata "config" -> transformer.pdd_sigmas), else the release's."""
    try:
        cfg = json.loads((meta or {}).get("config") or "{}")
        sigmas = tuple(float(s) for s in cfg.get("transformer", {}).get("pdd_sigmas") or ())
    except (ValueError, TypeError, AttributeError):
        sigmas = ()
    return sigmas if len(sigmas) >= 2 and sigmas[-1] == 0.0 else C.SIGMAS


def detect(header: dict[str, Any], meta: dict[str, Any] | None = None, *, gguf: bool = False) -> FileInfo:
    prefix = find_prefix(header)
    names = names_of(header, prefix)
    if any(k.startswith("audio_patch_proj.") for k in names):
        raise NotH3Image("this is a MiniMax H3 video-with-sound transformer (audio_patch_proj), not H3-Image")
    shapes = {k: tuple(int(d) for d in getattr(v, "shape", ())) for k, v in names.items()}
    cfg = config_from(shapes)
    if cfg.out_heads < 2:
        raise NotH3Image("final_layer.video_out has one head: not a step-distilled H3-Image transformer")
    kinds = Counter(str(getattr(names[k], "dtype", "")) for k in names
                    if k.startswith("blocks.") and k.endswith(".weight") and len(getattr(names[k], "shape", ())) == 2)
    top = kinds.most_common(1)[0][0] if kinds else "BF16"
    if gguf:
        storage, quant = f"gguf:{top}", "gguf"
    elif any(k.endswith(".comfy_quant") for k in names):
        storage, quant = _quant_format(header) or _DTYPES.get(top, top.lower()), "comfy_quant"
    elif any(k.endswith(".weight_scale") for k in names):
        storage, quant = _DTYPES.get(top, top.lower()), "scaled"
    else:
        storage, quant = _DTYPES.get(top, top.lower()), None
    sigmas = _sigmas(meta)
    if len(sigmas) - 1 != cfg.out_heads:
        raise NotH3Image(f"the file has {cfg.out_heads} output heads for a {len(sigmas) - 1}-step grid")
    return FileInfo(prefix, storage, quant, cfg, gguf, sigmas)


def inspect(path: str | Path) -> FileInfo:
    from graft_core.loading.state_dict import is_gguf, read_header

    header, meta = read_header(path)
    return detect(header, meta, gguf=is_gguf(Path(path)))
