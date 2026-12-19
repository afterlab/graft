"""Header facts and the model loader of InfiniteTalk / MultiTalk: the base Wan 2.1 I2V 14B DiT (release names with an
optional `model.diffusion_model.` / `diffusion_model.` prefix; bf16, fp16, scaled fp8, comfy_quant, GGUF as stored) and
the audio branch from the InfiniteTalk / MultiTalk file (fp32, fp16 or plain fp8 as stored), or one file with both. Built
on meta with the files' sizes and assigned through the quant interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.families.wan.infinitetalk.network import InfiniteTalkModel, TalkConfig, talk_config_from
from graft_core.families.wan.inspect import PREFIXES, SKIPPED, FileInfo, NotWan, find_prefix, network_name
from graft_core.families.wan.network import STORED, config_from, float32_regions
from graft_core.families.wan.s2v.loaders import convert, storage_of

LOADER = "graft_core.wan_infinitetalk"
MARKER = "audio_proj.proj1.weight"
STORAGE = {"auto": None, "bf16": torch.bfloat16, "fp8_e4m3fn": torch.float8_e4m3fn}
COMPUTE = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


@dataclass(frozen=True)
class TalkFiles:
    base: FileInfo  # the Wan file (its sizes in `base.config`)
    config: TalkConfig
    merged: bool  # the audio branch is in the Wan file
    patch_prefix: str = ""
    patch_storage: str = ""


def _names(header: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {network_name(k, prefix): v for k, v in header.items() if k.startswith(prefix) and not k.endswith(SKIPPED)}


def base_info(path: str | Path) -> FileInfo:
    """The Wan file's facts; it must be Wan 2.1 I2V 14B (36 input channels and the CLIP image projection)."""
    from graft_core.loading.state_dict import is_gguf, read_header

    header, _ = read_header(path)
    prefix = find_prefix(header)
    names = _names(header, prefix)
    cfg = config_from(names)
    if cfg.model_type != "i2v":
        raise NotWan(f"InfiniteTalk and MultiTalk run on Wan 2.1 I2V 14B (36 input channels and the CLIP image projection); this file is a "
                     f"{cfg.model_type} model")
    storage, quant = storage_of(names, is_gguf(Path(path)))
    return FileInfo(prefix, storage, quant, cfg, is_gguf(Path(path)))


def patch_prefix(header: dict[str, Any]) -> str:
    for prefix in ("", *PREFIXES):
        if prefix + MARKER in header:
            return prefix
    raise NotWan("not an InfiniteTalk / MultiTalk file (no audio_proj tensors)")


def inspect(base: str | Path, patch: str | Path | None = None) -> TalkFiles:
    from graft_core.loading.state_dict import read_header

    info = base_info(base)
    header, _ = read_header(base)
    names = _names(header, info.prefix)
    if MARKER in names:
        return TalkFiles(info, talk_config_from(names, info.config), merged=True)
    if patch is None:
        raise NotWan("this Wan file has no audio branch: set the InfiniteTalk / MultiTalk file")
    pheader, _ = read_header(patch)
    pp = patch_prefix(pheader)
    pnames = _names(pheader, pp)
    pstorage, _q = storage_of({k: v for k, v in pnames.items() if ".audio_cross_attn." in k}, False)
    return TalkFiles(info, talk_config_from(pnames, info.config), merged=False, patch_prefix=pp, patch_storage=pstorage)


def build(path: str, patch: str | None = None, *, storage: str = "auto", compute_dtype: torch.dtype = torch.bfloat16,
          device: str = "cpu") -> nn.Module:
    from graft_core.components.quant import read_quant_state
    from graft_core.loading.quant import load_quantized
    from graft_core.loading.meta import empty_module

    files = inspect(path, patch)
    model = empty_module(lambda: InfiniteTalkModel(files.config))
    prefix = files.base.prefix
    state = convert(read_quant_state(path, prefixes=[prefix] if prefix else None), prefix)
    if not files.merged:
        pp = files.patch_prefix
        state.update(convert(read_quant_state(patch, prefixes=[pp] if pp else None), pp))
    load_quantized(model, state, device=device, compute_dtype=compute_dtype, storage=STORAGE[storage], stored=STORED)
    float32_regions(model)
    model.compute_dtype = compute_dtype
    return model.eval().requires_grad_(False)


@g.model_loader(LOADER)
def load_infinitetalk(descriptor: dict[str, Any]) -> nn.Module:
    return build(descriptor["path"], descriptor.get("patch_path"), storage=descriptor.get("weight_dtype", "auto"),
                 compute_dtype=COMPUTE.get(str(descriptor.get("compute_dtype", "bf16")), torch.bfloat16))
