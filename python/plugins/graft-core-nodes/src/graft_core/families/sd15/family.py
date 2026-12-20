"""The SD 1.x family spec (graft_core.family): UNet adapter, LoRA index, eps sampling on the scaled-linear schedule."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g

from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, TextSlot, register_family
from graft_core.family.fitting import fitting


def _sampling(arch: str) -> SamplingDefaults:
    return SamplingDefaults(kind="discrete", prediction="eps", steps=20, cfg=7.0, sampler="euler_ancestral", scheduler="normal")


g.arch_spec("sd15", "SD 1.5", latent={"channels": 4, "downscale": 8, "max_pixels": 1024 * 1024}, sampling=fitting(_sampling("sd15")))


def _inspect(path: Path) -> Any:
    from graft_core.families.sd15 import checkpoint as ckpt
    from graft_core.loading.state_dict import read_header

    tensors, _ = read_header(path)
    shapes = {k: v.shape for k, v in tensors.items()}
    ckpt.check_sd15(shapes)
    return ckpt.detect_prediction(shapes, path)


def _load(descriptor: dict) -> Any:
    from graft_core.families.sd15.loaders import load_unet

    return load_unet(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.families.sd15.adapter import Sd15Adapter

    return Sd15Adapter(module, device)


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    from graft_core.families.sd15.lora import lora

    return lora(arch, base)


SPEC = FamilySpec(
    arch="sd15",
    title="SD 1.5",
    latent=LatentLayout(kind="image", channels=4, spatial=8, pixel_multiple=8),
    references=False,
    sampling=_sampling,
    adapter=_adapter,
    inspect=_inspect,
    load_network=_load,
    text=(TextSlot(name="te1", runtime="clip", subtype="clip_l"),),
    vae="kl",
    lora=_lora,
    lora_component="unet",
)

register_family(SPEC)
