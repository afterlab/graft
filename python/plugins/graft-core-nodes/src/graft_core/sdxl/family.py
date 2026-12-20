"""The SDXL family spec (graft_core.family): today's loaders, adapter, LoRA index and sampling defaults."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g

from graft_core.family.fitting import fitting
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, TextSlot, register_family


def _sampling(arch: str) -> SamplingDefaults:
    # What a Sampler fed by SDXL is set to: the Sampler's own defaults (28 steps, CFG 6, euler, normal).
    return SamplingDefaults(kind="discrete", prediction="eps", steps=28, cfg=6.0, sampler="euler", scheduler="normal")


# Max_pixels: size presets above it are not offered for the family.
g.arch_spec("sdxl", "SDXL", latent={"channels": 4, "downscale": 8, "max_pixels": 1048576}, sampling=fitting(_sampling("sdxl")))


def _inspect(path: Path) -> Any:
    from graft_core.loading import sdxl as ckpt
    from graft_core.loading.state_dict import read_header

    tensors, _ = read_header(path)
    shapes = {k: v.shape for k, v in tensors.items()}
    ckpt.check_sdxl(shapes)
    return ckpt.detect_prediction(shapes)


def _load(descriptor: dict) -> Any:
    from graft_core.sdxl.loaders import load_unet

    return load_unet(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.sampling.models import UnetAdapter

    return UnetAdapter(module, device)


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    from graft_core.loras.targets import sdxl_clip_indexes, sdxl_model_index

    return sdxl_clip_indexes() if base is None else {"model": sdxl_model_index(arch, base)}


SPEC = FamilySpec(
    arch="sdxl",
    title="SDXL",
    latent=LatentLayout(kind="image", channels=4, spatial=8, pixel_multiple=8),
    references=False,
    sampling=_sampling,
    adapter=_adapter,
    inspect=_inspect,
    load_network=_load,
    text=(TextSlot(name="te1", runtime="clip", subtype="clip_l"), TextSlot(name="te2", runtime="clip", subtype="clip_g")),
    vae="kl",
    lora=_lora,
    lora_component="unet",
)

register_family(SPEC)
