"""Header facts and the model loader of SCAIL-2: the shared Wan inspection on the file without its pose and mask
embeddings, built on meta and assigned through the quant interface (bf16 / fp16 as stored, scaled fp8, int8 and
ConvRot int8, nvfp4 / mxfp8 mixes and GGUF stay as stored)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.families.wan import inspect as wi
from graft_core.families.wan.network import STORED, float32_regions
from graft_core.families.wan.scail.network import ScailConfig, ScailModel

LOADER = "graft_core.wan_scail_dit"
EXTRA = ("patch_embedding_pose.", "patch_embedding_mask.")
_STORAGE = {"auto": None, "bf16": torch.bfloat16, "fp8_e4m3fn": torch.float8_e4m3fn}
_COMPUTE = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


class NotScail(ValueError):
    pass


@dataclass(frozen=True)
class ScailInfo:
    base: wi.FileInfo
    config: ScailConfig


def detect(header: dict[str, Any], *, gguf: bool = False, meta: dict[str, Any] | None = None) -> ScailInfo:
    prefix = wi.find_prefix(header)
    extra = {wi.network_name(k, prefix): v for k, v in header.items() if wi.network_name(k, prefix).startswith(EXTRA)}
    if "patch_embedding_pose.weight" not in extra or "patch_embedding_mask.weight" not in extra:
        raise NotScail("not a SCAIL-2 network (no patch_embedding_pose / patch_embedding_mask)")
    base = wi.detect({k: v for k, v in header.items() if not wi.network_name(k, prefix).startswith(EXTRA)}, gguf=gguf, meta=meta)
    cfg = base.config
    mask_dim = int(tuple(getattr(extra["patch_embedding_mask.weight"], "shape", extra["patch_embedding_mask.weight"]))[1])
    if cfg.img_dim is None or cfg.out_dim != 16 or cfg.in_dim != cfg.out_dim + 4:
        raise NotScail(f"a SCAIL-2 network takes 20 input channels and CLIP tokens; this one has {cfg.in_dim} and "
                       f"{'no' if cfg.img_dim is None else 'a'} CLIP branch")
    return ScailInfo(base, ScailConfig(**asdict(cfg), mask_dim=mask_dim))


def inspect(path: str | Path) -> ScailInfo:
    from graft_core.loading.state_dict import is_gguf, read_header

    header, meta = read_header(path)
    return detect(header, gguf=is_gguf(Path(path)), meta=meta)


def convert(state: dict[str, Any], info: ScailInfo) -> dict[str, Any]:
    from graft_core.families.wan.loaders import convert as wan_convert

    return wan_convert(state, info.base)


def build(path: str, *, storage: str = "auto", compute_dtype: torch.dtype = torch.bfloat16, device: str = "cpu") -> nn.Module:
    from graft_core.components.quant import read_quant_state
    from graft_core.loading.quant import load_quantized
    from graft_core.loading.meta import empty_module

    info = inspect(path)
    model = empty_module(lambda: ScailModel(info.config))
    prefix = info.base.prefix
    state = convert(read_quant_state(path, prefixes=[prefix] if prefix else None), info)
    load_quantized(model, state, device=device, compute_dtype=compute_dtype, storage=_STORAGE[storage], stored=STORED)
    float32_regions(model)
    model.compute_dtype = compute_dtype
    return model.eval().requires_grad_(False)


@g.model_loader(LOADER)
def load_scail(descriptor: dict[str, Any]) -> nn.Module:
    return build(descriptor["path"], storage=descriptor.get("weight_dtype", "auto"),
                 compute_dtype=_COMPUTE.get(str(descriptor.get("compute_dtype", "bf16")), torch.bfloat16))
