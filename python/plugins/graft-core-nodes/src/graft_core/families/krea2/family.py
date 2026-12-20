"""The Krea 2 family spec: a 16-channel latent at /8 packed 2x2 (sides multiples of 16), flow sampling with
CFG (Raw: resolution-aware dynamic shift, 52 steps, CFG 4.5; Turbo: fixed mu 1.15, 8 steps, CFG 1, one pass), the
Qwen3-VL-4B text slot, the Qwen-Image VAE (Wan 2.1 layout), LoRA by the original module names, and the header rules of
the transformer files."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import graft as g

from graft_core.families.krea2 import config as C
from graft_core.family.fitting import fitting, variant as fitting_variant
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, TextSlot, register_family

ARCH = "krea2"
TITLE = "Krea 2"

# Transformer files: the text-fusion projector (12 tapped states to 1), the gated attention and the 64-wide input.
g.model_rule("diffusion_model", arch=ARCH, prefixes=["", "model.diffusion_model.", "diffusion_model."],
             tensors=[{"name": "txtfusion.projector.weight", "shape": [1, None]}, {"name": "first.weight", "shape": [None, 64]},
                      {"name": "blocks.0.attn.gate.weight"}], description=f"{TITLE} transformer")
g.model_rule("diffusion_model", arch=ARCH, prefixes=["", "transformer."],
             tensors=[{"name": "text_fusion.projector.weight", "shape": [1, None]}, {"name": "img_in.weight", "shape": [None, 64]},
                      {"name": "transformer_blocks.0.attn.to_gate.weight"}], description=f"{TITLE} transformer (diffusers)")


def _sampling(arch: str) -> SamplingDefaults:
    return SamplingDefaults(kind="flow", prediction="flow", shift=dict(C.RAW_SHIFT), steps=C.RAW_STEPS, cfg=C.RAW_CFG, sampler="euler",
                            scheduler="simple", cfg_mode="from_cond")


# What a Sampler fed by Krea 2 is set to: Raw's (the shipped default), or Turbo's when the loader or the file name says Turbo.
g.arch_spec(ARCH, TITLE, latent={"channels": C.LATENT_CHANNELS, "downscale": C.SPATIAL, "size_step": C.PIXEL_MULTIPLE, "max_pixels": 2048 * 1024},
            sampling=fitting(_sampling(ARCH), [
                fitting_variant("turbo", replace(_sampling(ARCH), steps=C.TURBO_STEPS, cfg=C.TURBO_CFG), words=[C.TURBO_WORD]),
                fitting_variant("raw", _sampling(ARCH))]))


def _inspect(path: Path) -> Any:
    from graft_core.families.krea2.inspect import inspect

    return inspect(path)


def _load(descriptor: dict) -> Any:
    from graft_core.families.krea2.loaders import load_transformer

    return load_transformer(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.families.krea2.adapter import Krea2Adapter

    return Krea2Adapter(module, device, descriptor)


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    from graft_core.families.krea2.lora_keys import lora

    return lora(arch, base)


def _activation(shape: tuple[int, ...], rows: int, descriptor: dict) -> int:
    """Peak transient bytes of one call: the joint sequence (2x2 image tokens + about 100 text tokens) through the block's
    widest buffers (the 16384-wide SwiGLU, repeated key / value heads), bf16."""
    tokens = (int(shape[-2]) // C.PATCH) * (int(shape[-1]) // C.PATCH) + 100
    return rows * tokens * 6144 * 2 * 14


SPEC = FamilySpec(
    arch=ARCH,
    title=TITLE,
    latent=LatentLayout(kind="image", channels=C.LATENT_CHANNELS, spatial=C.SPATIAL, pixel_multiple=C.PIXEL_MULTIPLE),
    references=True,
    sampling=_sampling,
    adapter=_adapter,
    inspect=_inspect,
    load_network=_load,
    text=(TextSlot(name="qwen", runtime="decoder_llm", subtype="qwen3vl_4b", options={"recipe": "krea2"}),),
    vae="wan21",
    lora=_lora,
    lora_component="transformer",
    patch_points=("krea2.pre_blocks",),
    activation=_activation,
)

register_family(SPEC)
