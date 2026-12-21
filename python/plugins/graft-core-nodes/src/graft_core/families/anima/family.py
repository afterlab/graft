"""The Anima family spec (graft_core.family): Cosmos-Predict2 2B DiT with the LLM adapter, Qwen3 0.6B text slot,
the Qwen-Image VAE, flow matching at model time sigma with sigma shift 3 (diffusers' Anima converter schedules with
`FlowMatchEulerDiscreteScheduler(shift=3.0)`), er_sde / 30 steps / CFG 4 as the card's defaults."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import graft as g

from graft_core.family.fitting import fitting
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, TextSlot, register_family

ARCH = "anima"
SHIFT = 3.0

_MODEL_PREFIXES = ["net.", "model.diffusion_model.", "diffusion_model.", "model.diffusion_model.net."]
_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "output_proj")
RULES = [
    g.model_rule("diffusion_model", arch=ARCH, prefixes=_MODEL_PREFIXES, description="Anima DiT (Cosmos-Predict2 2B + LLM adapter)",
                 tensors=[{"name": "x_embedder.proj.1.weight", "shape": [None, 68]},
                          {"name": "blocks.0.adaln_modulation_self_attn.1.weight"},
                          {"name": "llm_adapter.embed.weight"}]),
    # Wan's blocks also have a `self_attn` (its projections are q, k, v, o): only the projection names are Anima's own.
    *(g.model_rule("lora", arch=ARCH, prefixes=["diffusion_model.", "transformer."], description="Anima LoRA (original names)",
                   tensors=[{"name": f"blocks.0.self_attn.{proj}.*"}]) for proj in _PROJECTIONS),
    *(g.model_rule("lora", arch=ARCH, description="Anima LoRA (kohya names)", tensors=[{"name": f"lora_unet_blocks_0_self_attn_{proj}.*"}])
      for proj in _PROJECTIONS),
    g.model_rule("lora", arch=ARCH, prefixes=["transformer."], description="Anima LoRA (diffusers names)",
                 tensors=[{"name": "transformer_blocks.0.attn1.*"}, {"name": "transformer_blocks.0.norm1.linear_1.*"}]),
]


def _sampling(arch: str) -> SamplingDefaults:
    return SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "shift", "shift": SHIFT}, steps=30, cfg=4.0,
                            sampler="er_sde", scheduler="simple")


g.arch_spec(ARCH, "Anima", latent={"channels": 16, "downscale": 8, "size_step": 16, "max_pixels": 1536 * 1536}, sampling=fitting(_sampling(ARCH)))


def _inspect(path: Path) -> Any:
    from graft_core.families.anima.inspect import inspect_file

    return inspect_file(path)


def _load(descriptor: dict) -> Any:
    from graft_core.families.anima.loaders import load_dit

    return load_dit(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.families.anima.adapter import AnimaAdapter

    return AnimaAdapter(module, device, descriptor)


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    from graft_core.families.anima.lora_keys import lora

    return lora(arch, base)


def _activation(shape: tuple[int, ...], rows: int, descriptor: dict) -> int:
    """Bytes of one call: tokens x width x (MLP 4x + attention and AdaLN temporaries) in bf16, per batched entry."""
    frames = shape[2] if len(shape) == 5 else 1
    tokens = frames * math.ceil(shape[-2] / 2) * math.ceil(shape[-1] / 2)
    return int(rows * shape[0] * tokens * 2048 * 2 * 14)


SPEC = FamilySpec(
    arch=ARCH,
    title="Anima",
    latent=LatentLayout(kind="image", channels=16, spatial=8, pixel_multiple=16),
    references=False,
    sampling=_sampling,
    adapter=_adapter,
    rules=RULES,
    inspect=_inspect,
    load_network=_load,
    text=(TextSlot(name="qwen", runtime="decoder_llm", subtype="qwen3_06b", options={"recipe": "anima"}),),
    vae="wan21",
    lora=_lora,
    lora_component="transformer",
    patch_points=("anima.pre_blocks", "anima.block.<i>.post"),
    activation=_activation,
)

register_family(SPEC)
