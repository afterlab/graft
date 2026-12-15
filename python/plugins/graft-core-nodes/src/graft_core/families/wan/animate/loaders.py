"""Header facts and the model loader of the Wan 2.2 Animate DiT (the S2V loader's helpers: prefix, storage, quant
formats, the quant interface)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.families.wan.animate.animate2 import WanAnimate2Model, animate2_config_from
from graft_core.families.wan.animate.network import AnimateConfig, WanAnimateModel, animate_config_from
from graft_core.families.wan.network import WanConfig
from graft_core.families.wan.inspect import FileInfo, NotWan
from graft_core.families.wan.s2v.loaders import COMPUTE, build_with, names_of, storage_of

LOADER = "graft_core.wan_animate"
LOADER2 = "graft_core.wan_animate2"
MARKERS = ("pose_patch_embedding.weight", "motion_encoder.dec.direction.weight", "face_adapter.fuser_blocks.0.linear2.weight")
MARKERS2 = ("blocks.0.block.self_attn.q.weight", "blocks.0.block.cross_attn.k_img.weight", "img_emb.proj.1.weight")


def detect(header: dict[str, Any], *, gguf: bool = False) -> tuple[FileInfo, AnimateConfig]:
    prefix, names = names_of(header, MARKERS, "a Wan Animate model")
    storage, quant = storage_of(names, gguf)
    cfg = animate_config_from(names)
    return FileInfo(prefix, storage, quant, cfg.base, gguf), cfg


def inspect(path: str | Path) -> tuple[FileInfo, AnimateConfig]:
    from graft_core.loading.state_dict import is_gguf, read_header

    header, _ = read_header(path)
    return detect(header, gguf=is_gguf(Path(path)))


def build(path: str, *, storage: str = "auto", compute_dtype: torch.dtype = torch.bfloat16, device: str = "cpu") -> nn.Module:
    info, cfg = inspect(path)
    return build_with(path, info, lambda: WanAnimateModel(cfg), storage=storage, compute_dtype=compute_dtype, device=device)


@g.model_loader(LOADER)
def load_animate(descriptor: dict[str, Any]) -> nn.Module:
    return build(descriptor["path"], storage=descriptor.get("weight_dtype", "auto"),
                 compute_dtype=COMPUTE.get(str(descriptor.get("compute_dtype", "bf16")), torch.bfloat16))


def detect2(header: dict[str, Any], *, gguf: bool = False) -> tuple[FileInfo, WanConfig]:
    from graft_core.families.wan.animate.animate2 import file_names
    from graft_core.families.wan.inspect import SKIPPED, find_prefix, network_name

    prefix = find_prefix(file_names(header))
    names = {network_name(k, prefix): v for k, v in header.items() if k.startswith(prefix) and not k.endswith(SKIPPED)}
    if not all(m in names for m in MARKERS2):
        raise NotWan("not a Wan Animate-2 model (no blocks.N.block.* tensors)")
    storage, quant = storage_of(names, gguf)
    cfg = animate2_config_from(names)
    return FileInfo(prefix, storage, quant, cfg, gguf), cfg


def inspect2(path: str | Path) -> tuple[FileInfo, WanConfig]:
    from graft_core.loading.state_dict import is_gguf, read_header

    header, _ = read_header(path)
    return detect2(header, gguf=is_gguf(Path(path)))


def build2(path: str, *, storage: str = "auto", compute_dtype: torch.dtype = torch.bfloat16, device: str = "cpu",
           kv_device: str | None = None) -> nn.Module:
    info, cfg = inspect2(path)
    model = build_with(path, info, lambda: WanAnimate2Model(cfg), storage=storage, compute_dtype=compute_dtype, device=device)
    model.kv_device = kv_device
    return model


@g.model_loader(LOADER2)
def load_animate2(descriptor: dict[str, Any]) -> nn.Module:
    return build2(descriptor["path"], storage=descriptor.get("weight_dtype", "auto"),
                  compute_dtype=COMPUTE.get(str(descriptor.get("compute_dtype", "bf16")), torch.bfloat16),
                  kv_device="cpu" if descriptor.get("kv_cache") == "cpu" else None)
