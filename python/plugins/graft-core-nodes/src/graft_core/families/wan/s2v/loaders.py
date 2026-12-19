"""Header facts and the model loader of the Wan 2.2 S2V DiT (and the helpers the Animate loader shares): the release
names with an optional `model.diffusion_model.` / `diffusion_model.` prefix, built on meta with the file's sizes and
assigned through the quant interface (bf16 / fp16 as stored, legacy scaled fp8, comfy_quant and the other Q1 formats
stay quantised, GGUF stays GGUF)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.families.wan.inspect import SCALE_MARKER, SKIPPED, FileInfo, NotWan, find_prefix, network_name
from graft_core.families.wan.network import STORED, float32_regions
from graft_core.families.wan.s2v.network import S2VConfig, WanS2VModel, s2v_config_from

LOADER = "graft_core.wan_s2v"
MARKERS = ("casual_audio_encoder.weights", "audio_injector.injector.0.q.weight", "frame_packer.proj.weight")
STORAGE = {"auto": None, "bf16": torch.bfloat16, "fp8_e4m3fn": torch.float8_e4m3fn}
COMPUTE = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_DTYPES = {"BF16": "bf16", "F16": "fp16", "F32": "fp32", "F8_E4M3": "fp8_e4m3fn", "F8_E5M2": "fp8_e5m2", "I8": "int8"}


def names_of(header: dict[str, Any], markers: tuple[str, ...], what: str) -> tuple[str, dict[str, Any]]:
    """(prefix, header by network name) of a Wan-based file that holds every one of `markers`."""
    prefix = find_prefix(header)
    names = {network_name(k, prefix): v for k, v in header.items() if k.startswith(prefix) and not k.endswith(SKIPPED)}
    if not all(m in names for m in markers):
        raise NotWan(f"not {what} (no {' / '.join(m.split('.')[0] for m in markers)} tensors)")
    return prefix, names


def storage_of(names: dict[str, Any], gguf: bool) -> tuple[str, str | None]:
    """(storage of the block linears, quant format) as the Wan loader reads them."""
    kinds = Counter(str(getattr(names[k], "dtype", "")) for k in names
                    if k.startswith("blocks.") and k.endswith(".weight") and len(getattr(names[k], "shape", ())) == 2)
    top = kinds.most_common(1)[0][0] if kinds else "BF16"
    if gguf:
        return f"gguf:{top}", "gguf"
    quant = None
    if any(k.endswith(".comfy_quant") for k in names):
        quant = "comfy_quant"
    elif SCALE_MARKER in names or any(k.endswith((".weight_scale", ".scale_weight")) for k in names):
        quant = "scaled"
    return _DTYPES.get(top, top.lower()), quant


def detect(header: dict[str, Any], *, gguf: bool = False) -> tuple[FileInfo, S2VConfig]:
    prefix, names = names_of(header, MARKERS, "a Wan S2V model")
    storage, quant = storage_of(names, gguf)
    cfg = s2v_config_from(names)
    return FileInfo(prefix, storage, quant, cfg.base, gguf), cfg


def inspect(path: str | Path) -> tuple[FileInfo, S2VConfig]:
    from graft_core.loading.state_dict import is_gguf, read_header

    header, _ = read_header(path)
    return detect(header, gguf=is_gguf(Path(path)))


def convert(state: dict[str, Any], prefix: str) -> dict[str, Any]:
    """File keys -> network keys: the prefix, ComfyUI's attention hints and the scaled-fp8 marker dropped."""
    return {network_name(k, prefix): v for k, v in state.items()
            if not k.endswith(SKIPPED) and network_name(k, prefix) != SCALE_MARKER}


def build_with(path: str, info: FileInfo, factory: Callable[[], nn.Module], *, storage: str = "auto",
               compute_dtype: torch.dtype = torch.bfloat16, device: str = "cpu") -> nn.Module:
    from graft_core.components.quant import read_quant_state
    from graft_core.loading.quant import load_quantized
    from graft_core.loading.meta import empty_module

    model = empty_module(factory)
    state = convert(read_quant_state(path, prefixes=[info.prefix] if info.prefix else None), info.prefix)
    load_quantized(model, state, device=device, compute_dtype=compute_dtype, storage=STORAGE[storage], stored=STORED)
    float32_regions(model)
    model.compute_dtype = compute_dtype
    return model.eval().requires_grad_(False)


def build(path: str, *, storage: str = "auto", compute_dtype: torch.dtype = torch.bfloat16, device: str = "cpu") -> nn.Module:
    info, cfg = inspect(path)
    return build_with(path, info, lambda: WanS2VModel(cfg), storage=storage, compute_dtype=compute_dtype, device=device)


@g.model_loader(LOADER)
def load_s2v(descriptor: dict[str, Any]) -> nn.Module:
    return build(descriptor["path"], storage=descriptor.get("weight_dtype", "auto"),
                 compute_dtype=COMPUTE.get(str(descriptor.get("compute_dtype", "bf16")), torch.bfloat16))

