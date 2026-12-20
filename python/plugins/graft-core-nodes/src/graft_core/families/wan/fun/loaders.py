"""Header facts and the model loader of the Wan Fun networks: the shared Wan inspection on the file without its Fun
tensors (`ref_conv`, `control_adapter`), the Fun sizes read from those, built on meta and assigned through the quant
interface as the Wan loader does (bf16 / fp16 as stored, scaled fp8, the other quantised formats and GGUF stay as stored)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.families.wan import inspect as wi
from graft_core.families.wan.fun.network import CAMERA, MASK, FunConfig, FunWanModel
from graft_core.families.wan.network import STORED, float32_regions

LOADER = "graft_core.wan_fun_dit"
FUN_PREFIXES = ("ref_conv.", "control_adapter.")
_STORAGE = {"auto": None, "bf16": torch.bfloat16, "fp8_e4m3fn": torch.float8_e4m3fn}
_COMPUTE = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


class NotFun(ValueError):
    pass


@dataclass(frozen=True)
class FunInfo:
    base: wi.FileInfo  # the shared Wan facts (prefix, storage, quant)
    config: FunConfig

    @property
    def kind(self) -> str:
        return "control" if self.config.control_channels else "camera"

    @property
    def size(self) -> str:
        return "5B" if self.config.out_dim == 48 else "A14B"


def _shape(v: Any) -> tuple[int, ...]:
    return tuple(int(d) for d in getattr(v, "shape", v))


def detect(header: dict[str, Any], *, gguf: bool = False) -> FunInfo:
    prefix = wi.find_prefix(header)
    fun = {wi.network_name(k, prefix): v for k, v in header.items() if wi.network_name(k, prefix).startswith(FUN_PREFIXES)}
    base = wi.detect({k: v for k, v in header.items() if not wi.network_name(k, prefix).startswith(FUN_PREFIXES)}, gguf=gguf)
    cfg = base.config
    ref_dim = _shape(fun["ref_conv.weight"])[1] if "ref_conv.weight" in fun else None
    camera_dim = camera_down = None
    if "control_adapter.conv.weight" in fun:
        unshuffled = _shape(fun["control_adapter.conv.weight"])[1]
        camera_down = math.isqrt(unshuffled // CAMERA)
        if camera_down * camera_down * CAMERA != unshuffled:
            raise NotFun(f"control_adapter.conv takes {unshuffled} channels, not {CAMERA} x a square unshuffle factor")
        camera_dim = CAMERA
    blocks = len({k.split(".")[2] for k in fun if k.startswith("control_adapter.residual_blocks.")})
    fcfg = FunConfig(**asdict(cfg), ref_dim=ref_dim, camera_dim=camera_dim, camera_down=camera_down or 8, camera_blocks=blocks or 1)
    if cfg.img_dim is not None or cfg.out_dim not in (16, 48):
        raise NotFun("not a Wan Fun network (a CLIP image branch or an unknown latent)")
    if fcfg.control_channels not in (0, cfg.out_dim):
        raise NotFun(f"{cfg.in_dim} input channels do not match a Fun layout of a {cfg.out_dim}-channel latent "
                     f"(control {cfg.out_dim} + mask {MASK} + masked video {cfg.out_dim})")
    if not ref_dim and not camera_dim and not fcfg.control_channels:
        raise NotFun("a Wan Fun InP (start/end frame) or image-to-video file: load it with Load Wan model and Wan image to video")
    return FunInfo(base, fcfg)


def inspect(path: str | Path) -> FunInfo:
    from graft_core.loading.state_dict import is_gguf, read_header

    header, _ = read_header(path)
    return detect(header, gguf=is_gguf(Path(path)))


def convert(state: dict[str, Any], info: FunInfo) -> dict[str, Any]:
    from graft_core.families.wan.loaders import convert as wan_convert

    return wan_convert(state, info.base)


def build(path: str, *, storage: str = "auto", compute_dtype: torch.dtype = torch.bfloat16, device: str = "cpu") -> nn.Module:
    from graft_core.components.quant import read_quant_state
    from graft_core.loading.quant import load_quantized
    from graft_core.loading.meta import empty_module

    info = inspect(path)
    model = empty_module(lambda: FunWanModel(info.config))
    prefix = info.base.prefix
    state = convert(read_quant_state(path, prefixes=[prefix] if prefix else None), info)
    load_quantized(model, state, device=device, compute_dtype=compute_dtype, storage=_STORAGE[storage], stored=STORED)
    float32_regions(model)
    model.compute_dtype = compute_dtype
    return model.eval().requires_grad_(False)


@g.model_loader(LOADER)
def load_fun(descriptor: dict[str, Any]) -> nn.Module:
    return build(descriptor["path"], storage=descriptor.get("weight_dtype", "auto"),
                 compute_dtype=_COMPUTE.get(str(descriptor.get("compute_dtype", "bf16")), torch.bfloat16))
