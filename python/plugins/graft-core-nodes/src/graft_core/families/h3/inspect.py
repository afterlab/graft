"""Header-only facts of a MiniMax H3 (video with sound) transformer file: prefix, storage, quant format, sizes."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graft_core.families.h3_image.inspect import _DTYPES, _quant_format, find_prefix, names_of
from graft_core.families.minimax_dit.network import NetConfig, config_from


class NotH3(ValueError):
    pass


@dataclass(frozen=True)
class FileInfo:
    prefix: str
    storage: str  # bf16 | int8 | ... | gguf:Q4_K (the block linears' format)
    quant: str | None  # comfy_quant | scaled | gguf | None
    config: NetConfig
    gguf: bool


def detect(header: dict[str, Any], meta: dict[str, Any] | None = None, *, gguf: bool = False) -> FileInfo:
    try:
        prefix = find_prefix(header)
    except ValueError as err:
        raise NotH3(str(err)) from err
    names = names_of(header, prefix)
    if not any(k.startswith("audio_patch_proj.") for k in names):
        raise NotH3("no audio_patch_proj: an H3-Image transformer, not MiniMax H3 video with sound")
    if "final_layer.audio_out.weight" not in names:
        raise NotH3("no final_layer.audio_out")
    shapes = {k: tuple(int(d) for d in getattr(v, "shape", ())) for k, v in names.items()}
    cfg = config_from(shapes)
    if cfg.out_heads != 1:
        raise NotH3(f"final_layer.video_out has {cfg.out_heads} heads; MiniMax H3 video has one")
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
    return FileInfo(prefix, storage, quant, cfg, gguf)


def inspect(path: str | Path) -> FileInfo:
    from graft_core.loading.state_dict import is_gguf, read_header

    header, meta = read_header(path)
    return detect(header, meta, gguf=is_gguf(Path(path)))
