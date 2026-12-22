"""The Ideogram 4.6 dev family spec: a 128-channel latent at /16 (the FLUX.2 VAE in Ideogram's own latent statistics),
flow sampling on the resolution-aware logit-normal schedule in 12 steps without guidance, the Qwen3-VL-8B text slot,
references through Reference latent, LoRA by the network's own names and diffusers' split ones, and the header rules of
the single-file transformer."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import graft as g

from graft_core.families.ideogram46 import config as C
from graft_core.family.fitting import fitting, variant as fitting_variant
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, TextSlot, register_family

ARCH = "ideogram46"
TITLE = "Ideogram 4.6"
WIDTH, MLP = 4608, 12288
SCHEDULER = "ideogram_logit_normal"

_MARK = [{"name": "llm_cond_proj.weight", "shape": [None, None]}, {"name": "reference_latent_indicator.weight", "shape": [2, None]},
         {"name": "layers.0.attention.qkv.weight"}]
g.model_rule("diffusion_model", arch=ARCH, prefixes=["", "model.diffusion_model.", "diffusion_model."], tensors=_MARK,
             description=f"{TITLE} transformer")


def _sampling(arch: str) -> SamplingDefaults:
    return SamplingDefaults(kind="flow", prediction="flow", shift=dict(C.sampling_block("dev")["shift"]), steps=C.STEPS, cfg=1.0,
                            sampler="euler", scheduler=SCHEDULER, distilled=True)


# What a Sampler fed by Ideogram 4.6 is set to: 12 steps, or a step LoRA's count when the loader is set to it.
g.arch_spec(ARCH, TITLE, latent={"channels": C.LATENT_CHANNELS, "downscale": C.SPATIAL, "size_step": C.PIXEL_MULTIPLE, "max_pixels": C.MAX_PIXELS},
            sampling=fitting(_sampling(ARCH), [fitting_variant(name, replace(_sampling(ARCH), steps=n)) for name, n in C.STEP_VARIANTS.items()]))


def _inspect(path: Path) -> Any:
    from graft_core.families.ideogram46.inspect import inspect

    return inspect(path)


def _load(descriptor: dict) -> Any:
    from graft_core.families.ideogram46.loaders import load_transformer

    return load_transformer(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.families.ideogram46.adapter import Ideogram46Adapter

    return Ideogram46Adapter(module, device, descriptor)


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    from graft_core.families.ideogram46.lora_keys import lora

    return lora(arch, base)


def _activation(shape: tuple[int, ...], rows: int, descriptor: dict) -> int:
    """Peak transient bytes of one call: the whole sequence (text, references and image tokens) through a block, its
    residual, norms, q, k, v and attention output (about 16x the width) and the SwiGLU (3x the hidden width), bf16."""
    prompts = (descriptor.get("call") or {}).get("prompts") or [{"text": 300, "references": []}]
    refs = max(sum(h * w for h, w in p.get("references") or []) // 4 for p in prompts)
    text = max(int(p.get("text", 300)) for p in prompts)
    tokens = int(shape[-2]) * int(shape[-1]) + text + refs
    return rows * tokens * (WIDTH * 16 + MLP * 3) * 2


SPEC = FamilySpec(
    arch=ARCH,
    title=TITLE,
    latent=LatentLayout(kind="image", channels=C.LATENT_CHANNELS, spatial=C.SPATIAL, pixel_multiple=C.PIXEL_MULTIPLE),
    references=True,
    sampling=_sampling,
    adapter=_adapter,
    inspect=_inspect,
    load_network=_load,
    text=(TextSlot(name="qwen", runtime="decoder_llm", subtype="qwen3vl_8b", options={"recipe": "ideogram46"}),),
    vae="ideogram46",
    lora=_lora,
    lora_component="transformer",
    patch_points=("ideogram46.pre_blocks", "ideogram46.block.{i}.post"),
    activation=_activation,
)

register_family(SPEC)
