"""Header facts and the model loader of the Wan VACE files: a VACE file is the Wan T2V network plus the VACE branch
(`vace_patch_embedding`, `vace_blocks.*`), built on meta as `VaceWanModel` with the file's sizes and assigned through the
quant interface as the Wan loader does (bf16 / fp16 as stored, scaled fp8 and the other quantised formats and GGUF stay
as stored)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.families.wan import inspect as wi
from graft_core.families.wan.network import STORED, float32_regions
from graft_core.families.wan.vace.network import VaceConfig, VaceWanModel, layers_for

LOADER = "graft_core.wan_vace_dit"
VACE_GROUPS = ("vace_patch_embedding.", "vace_blocks.")
_STORAGE = {"auto": None, "bf16": torch.bfloat16, "fp8_e4m3fn": torch.float8_e4m3fn}
_COMPUTE = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


class NotVace(ValueError):
    pass


@dataclass(frozen=True)
class VaceInfo:
    base: wi.FileInfo  # the Wan network's facts (prefix, storage, quant, sizes)
    config: VaceConfig


def _shape(v: Any) -> tuple[int, ...]:
    return tuple(int(d) for d in getattr(v, "shape", v))


def detect(header: dict[str, Any], *, gguf: bool = False) -> VaceInfo:
    prefix = next((p for p in ("", *wi.PREFIXES) if p + "vace_patch_embedding.weight" in header), None)
    if prefix is None:
        raise NotVace("not a Wan VACE file (no vace_patch_embedding tensor)")
    names = {wi.network_name(k, prefix): v for k, v in header.items() if k.startswith(prefix) and not k.endswith(wi.SKIPPED)}
    vace = {k: v for k, v in names.items() if k.startswith(VACE_GROUPS)}
    count = len({k.split(".")[1] for k in vace if k.startswith("vace_blocks.")})
    if not count:
        raise NotVace("a vace_patch_embedding without vace_blocks")
    if not any(k.startswith("blocks.") for k in names):
        raise NotVace("the VACE branch only, without the Wan network: load a full VACE file (the network and its vace_blocks)")
    if any(".before_proj." in k and k.split(".")[1] != "0" for k in vace):
        raise NotVace("before_proj on a VACE block other than the first")
    base = wi.detect({k: v for k, v in header.items() if not wi.network_name(k, prefix).startswith(VACE_GROUPS)}, gguf=gguf)
    cfg = base.config
    pe = _shape(vace["vace_patch_embedding.weight"])
    if cfg.model_type != "t2v" or cfg.dim != pe[0]:
        raise NotVace(f"a VACE branch of width {pe[0]} on a Wan {cfg.model_type} network of width {cfg.dim}")
    return VaceInfo(base, VaceConfig(block=cfg, layers=layers_for(count, cfg.num_layers), in_dim=pe[1]))


def inspect(path: str | Path) -> VaceInfo:
    from graft_core.loading.state_dict import is_gguf, read_header

    header, _ = read_header(path)
    return detect(header, gguf=is_gguf(Path(path)))


def convert(state: dict[str, Any], info: VaceInfo) -> dict[str, Any]:
    from graft_core.families.wan.loaders import convert as wan_convert

    return wan_convert(state, info.base)


def build(path: str, *, storage: str = "auto", compute_dtype: torch.dtype = torch.bfloat16, device: str = "cpu") -> nn.Module:
    from graft_core.components.quant import read_quant_state
    from graft_core.loading.quant import load_quantized
    from graft_core.loading.meta import empty_module

    info = inspect(path)
    model = empty_module(lambda: VaceWanModel(info.base.config, info.config))
    prefix = info.base.prefix
    state = convert(read_quant_state(path, prefixes=[prefix] if prefix else None), info)
    load_quantized(model, state, device=device, compute_dtype=compute_dtype, storage=_STORAGE[storage], stored=STORED)
    float32_regions(model)
    model.compute_dtype = compute_dtype
    return model.eval().requires_grad_(False)


@g.model_loader(LOADER)
def load_dit(descriptor: dict[str, Any]) -> nn.Module:
    return build(descriptor["path"], storage=descriptor.get("weight_dtype", "auto"),
                 compute_dtype=_COMPUTE.get(str(descriptor.get("compute_dtype", "bf16")), torch.bfloat16))
