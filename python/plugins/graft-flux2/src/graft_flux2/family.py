"""The FLUX.2 family spec (graft_core.family): klein 4B and 9B on the shared sampler, latent, VAE and LoRA nodes.

Arch ids: `flux2` (the VAE's latent), `flux2.klein4b` and `flux2.klein9b` (the transformer
files, told apart by their widths; dev has a guidance embedder and the Mistral-Small-3 text encoder, loaded with
Load FLUX.2 text encoder). The distilled klein files sample in 4 steps at CFG 1, the base (undistilled) files in
about 50 steps at CFG 4 with a negative prompt; both on FLUX.2's empirical resolution and step-count shift
(`compute_empirical_mu`). Text: the decoder-LLM runtime with Qwen3-4B (4B) or Qwen3-8B (9B), recipe `flux2.klein`.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import graft as g

from graft_core.toolkit.family import FamilySpec, LatentLayout, SamplingDefaults, TextSlot, fitting, fitting_variant, register_family

from graft_flux2 import text  # noqa: F401  (registers the recipe)
from graft_flux2.network import POINTS

VARIANTS = {"flux2.klein4b": "FLUX.2 klein 4B", "flux2.klein9b": "FLUX.2 klein 9B", "flux2.dev": "FLUX.2 dev"}

SHIFT = {"mode": "empirical", "fn": "flux2"}
LATENT = LatentLayout(kind="image", channels=128, spatial=16, pixel_multiple=16)
PREVIEW = str(Path(__file__).resolve().parents[2] / "preview_matrices.json")


def sampling_block(guidance: bool = False) -> dict[str, Any]:
    """The descriptor's `sampling` block: flow matching on the empirical shift (distilled and base alike)."""
    return {"kind": "flow", "guidance": guidance, "shift": dict(SHIFT)}


def _sampling(arch: str) -> SamplingDefaults:
    if arch == "flux2.dev":  # the guidance-distilled dev model: 50 steps, guidance 4 embedded (Flux2Guidance), CFG 1
        return SamplingDefaults(kind="flow", prediction="flow", shift=dict(SHIFT), guidance_embed=True, steps=50, cfg=1.0, sampler="euler",
                                scheduler="simple")
    return SamplingDefaults(kind="flow", prediction="flow", shift=dict(SHIFT), guidance_embed=False, steps=4, cfg=1.0, sampler="euler",
                            scheduler="simple")


# What a Sampler fed by FLUX.2 is set to: klein's distilled 4 steps, its base files' (the name says base) 50 steps at CFG 4, dev's own.
KLEIN_BASE = {"steps": 50, "cfg": 4.0}
g.arch_spec("flux2", "FLUX.2", latent={"channels": 128, "downscale": 16}, sampling=fitting(_sampling("flux2")))
for _arch, _title in VARIANTS.items():
    _base = [] if _arch == "flux2.dev" else [fitting_variant("base", replace(_sampling(_arch), **KLEIN_BASE), words=["base"])]
    g.arch_spec(_arch, _title, parent="flux2", sampling=fitting(_sampling(_arch), _base))


def _inspect(path: Path) -> Any:
    from graft_flux2.network import inspect_transformer

    return inspect_transformer(path)


def _load(descriptor: dict) -> Any:
    from graft_flux2.loaders import load_flux2_transformer

    return load_flux2_transformer(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.toolkit.sampling import compute_dtype

    from graft_flux2.adapter import Flux2Adapter

    return Flux2Adapter(module, device, dtype=compute_dtype("flow", module, descriptor))


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    from graft_flux2.lora import lora

    return lora(arch, base)


SPEC = FamilySpec(
    arch="flux2",
    title="FLUX.2",
    variants=VARIANTS,
    latent=LATENT,
    references=True,
    sampling=_sampling,
    adapter=_adapter,
    inspect=_inspect,
    load_network=_load,
    text=(TextSlot(name="qwen", runtime="decoder_llm", subtype="qwen3_4b", options={"recipe": "flux2.klein"}),
          TextSlot(name="qwen", runtime="decoder_llm", subtype="qwen3_8b", options={"recipe": "flux2.klein"})),
    vae="flux2",
    lora=_lora,
    lora_component="transformer",
    preview=PREVIEW,
    patch_points=POINTS,
)

register_family(SPEC)
