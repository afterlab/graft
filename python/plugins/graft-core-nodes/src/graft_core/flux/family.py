"""The FLUX.1 family spec (graft_core.family): today's loaders, adapter, LoRA index and sampling defaults
(dev: distilled guidance and the resolution shift; schnell: neither)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, TextSlot, register_family

VARIANTS = {"flux1.dev": "FLUX.1 dev", "flux1.schnell": "FLUX.1 schnell", "flux1.krea": "FLUX.1 Krea dev", "flux1.fill": "FLUX.1 Fill", "flux1.depth": "FLUX.1 Depth",
            "flux1.canny": "FLUX.1 Canny", "flux1.kontext": "FLUX.1 Kontext"}


def _sampling(arch: str) -> SamplingDefaults:
    if arch == "flux1.schnell":
        return SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "none"}, guidance_embed=False, steps=4)
    return SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "dynamic", "base_shift": 0.5, "max_shift": 1.15},
                            guidance_embed=True, steps=20)


def _load(descriptor: dict) -> Any:
    from graft_core.flux.loaders import load_flux_transformer

    return load_flux_transformer(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.sampling.model_sampling import SamplingSpec
    from graft_core.sampling.models import FluxAdapter, compute_dtype

    spec = SamplingSpec.of(descriptor, str(descriptor.get("arch") or "flux1"))
    return FluxAdapter(module, device, guidance=spec.guidance, dtype=compute_dtype("flow", module, descriptor))


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    from graft_core.loras.targets import flux_clip_indexes, flux_model_index

    return flux_clip_indexes() if base is None else {"model": flux_model_index(arch, base)}


SPEC = FamilySpec(
    arch="flux1",
    title="FLUX.1",
    variants=VARIANTS,
    latent=LatentLayout(kind="image", channels=16, spatial=8, pixel_multiple=16),
    references=False,
    sampling=_sampling,
    adapter=_adapter,
    load_network=_load,
    text=(TextSlot(name="te1", runtime="clip", subtype="clip_l"), TextSlot(name="te2", runtime="t5", subtype="t5_xxl")),
    vae="kl",
    lora=_lora,
    lora_component="transformer",
)

register_family(SPEC)
