"""The model loader of the HuMo DiT: the Wan loader's path (meta build sized from the file, the file's prefix dropped, the
quant interface: bf16 / fp16 as stored, fp8, scaled fp8, comfy_quant and GGUF stay as stored) with the HuMo network."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.families.wan.humo.network import HuMoConfig, HuMoModel, config_from
from graft_core.families.wan.inspect import _DTYPES, SCALE_MARKER, SKIPPED, find_prefix, network_name
from graft_core.families.wan.network import STORED, float32_regions

LOADER = "graft_core.wan_humo_dit"
MARKER = "audio_proj.audio_proj_glob_1.layer.weight"
_STORAGE = {"auto": None, "bf16": torch.bfloat16, "fp8_e4m3fn": torch.float8_e4m3fn}
_COMPUTE = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


class NotHuMo(ValueError):
    pass


@dataclass(frozen=True)
class HuMoInfo:
    prefix: str
    storage: str
    quant: str | None
    config: HuMoConfig
    gguf: bool


def detect(header: dict[str, Any], *, gguf: bool = False) -> HuMoInfo:
    try:
        prefix = find_prefix(header)
    except ValueError as err:
        raise NotHuMo(str(err)) from err
    names = {network_name(k, prefix): v for k, v in header.items() if k.startswith(prefix) and not k.endswith(SKIPPED)}
    if MARKER not in names:
        raise NotHuMo("not a HuMo model (no audio_proj / audio cross-attention tensors): load it with Load Wan model")
    kinds = Counter(str(getattr(names[k], "dtype", "")) for k in names
                    if k.startswith("blocks.") and k.endswith(".weight") and len(getattr(names[k], "shape", ())) == 2)
    top = kinds.most_common(1)[0][0] if kinds else "BF16"
    quant = None
    if gguf:
        storage, quant = f"gguf:{top}", "gguf"
    else:
        storage = _DTYPES.get(top, top.lower())
        if any(k.endswith(".comfy_quant") for k in names):
            quant = "comfy_quant"
        elif SCALE_MARKER in names or any(k.endswith((".weight_scale", ".scale_weight")) for k in names):
            quant = "scaled"
    return HuMoInfo(prefix, storage, quant, config_from(names), gguf)


def inspect(path: str | Path) -> HuMoInfo:
    from graft_core.loading.state_dict import is_gguf, read_header

    header, _ = read_header(path)
    return detect(header, gguf=is_gguf(Path(path)))


def convert(state: dict[str, Any], info: HuMoInfo) -> dict[str, Any]:
    """File keys -> network keys: the prefix, ComfyUI's attention hints and the scaled-fp8 marker dropped."""
    return {network_name(k, info.prefix): v for k, v in state.items()
            if not k.endswith(SKIPPED) and network_name(k, info.prefix) != SCALE_MARKER}


def build(path: str, *, storage: str = "auto", compute_dtype: torch.dtype = torch.bfloat16, device: str = "cpu") -> nn.Module:
    from graft_core.components.quant import read_quant_state
    from graft_core.loading.quant import load_quantized
    from graft_core.loading.meta import empty_module

    info = inspect(path)
    model = empty_module(lambda: HuMoModel(info.config))
    state = convert(read_quant_state(path, prefixes=[info.prefix] if info.prefix else None), info)
    load_quantized(model, state, device=device, compute_dtype=compute_dtype, storage=_STORAGE[storage], stored=STORED)
    float32_regions(model)
    model.compute_dtype = compute_dtype
    return model.eval().requires_grad_(False)


@g.model_loader(LOADER)
def load_dit(descriptor: dict[str, Any]) -> nn.Module:
    return build(descriptor["path"], storage=descriptor.get("weight_dtype", "auto"),
                 compute_dtype=_COMPUTE.get(str(descriptor.get("compute_dtype", "bf16")), torch.bfloat16))
