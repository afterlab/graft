"""The Qwen-Image 2.1 family spec: a 64-channel latent at /16, flow sampling (base: exponential dynamic shift with a
0.02 terminal, 40 steps, no CFG; Turbo: its saved sigmas), the Qwen3-VL-8B text slot, the qwen21 VAE, LoRA by the
network's own (single-file) names, and the header rules of the transformer files."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import graft as g

from graft_core.families.qwen_image21 import config as C
from graft_core.family.fitting import fitting, variant as fitting_variant
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, TextSlot, register_family

ARCH = "qwen_image21"
TITLE = "Qwen-Image 2.1"
WIDTH, LAYERS = 4096, 32
KV_TOKEN = 2 * LAYERS * WIDTH * 2  # bytes one prefix token holds in the KV cache: key and value in every block, bf16

# Transformer files: the text-norm marker only 2.1 has, the shared modulation and the input projection; the
# single-file release (bare names or a model.diffusion_model. prefix, safetensors or GGUF) and diffusers' layout.
_MARK = [{"name": "txt_in.text_norm.weight", "shape": [None]}, {"name": "modulation.1.weight", "shape": [None, None]},
         {"name": "img_in.weight", "shape": [None, C.LATENT_CHANNELS]}]
g.model_rule("diffusion_model", arch=ARCH, prefixes=["", "model.diffusion_model.", "diffusion_model."],
             tensors=[*_MARK, {"name": "transformer_blocks.0.img_mlp.gate_up.weight"}], description=f"{TITLE} transformer")
g.model_rule("diffusion_model", arch=ARCH, prefixes=["", "transformer."],
             tensors=[*_MARK, {"name": "transformer_blocks.0.img_mlp.gate_layer.weight"}], description=f"{TITLE} transformer (diffusers)")


def _sampling(arch: str) -> SamplingDefaults:
    return SamplingDefaults(kind="flow", prediction="flow", shift=dict(C.BASE_SHIFT), steps=C.BASE_STEPS, cfg=1.0, sampler="euler",
                            scheduler="simple")


# What a Sampler fed by Qwen-Image 2.1 is set to: Base's, Turbo's when the loader or the file name says Turbo, or one step LoRA's
# schedule length when the loader is set to it.
g.arch_spec(ARCH, TITLE, latent={"channels": C.LATENT_CHANNELS, "downscale": C.SPATIAL, "size_step": C.PIXEL_MULTIPLE, "max_pixels": 2752 * 1536},
            sampling=fitting(_sampling(ARCH), [
                fitting_variant("turbo", replace(_sampling(ARCH), steps=C.TURBO_STEPS), words=[C.TURBO_WORD]),
                *(fitting_variant(name, replace(_sampling(ARCH), steps=len(sigmas))) for name, sigmas in C.STEP_SIGMAS.items())]))


def _inspect(path: Path) -> Any:
    from graft_core.families.qwen_image21.inspect import inspect

    return inspect(path)


def _load(descriptor: dict) -> Any:
    from graft_core.families.qwen_image21.loaders import load_transformer

    return load_transformer(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.families.qwen_image21.adapter import QwenImage21Adapter

    return QwenImage21Adapter(module, device, descriptor)


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    from graft_core.families.qwen_image21.lora_keys import lora

    return lora(arch, base)


def _activation(shape: tuple[int, ...], rows: int, descriptor: dict) -> int:
    """Peak transient bytes of one call: the joint sequence (the text and the condition pictures, then the image tokens) through
    the fused SwiGLU (6x the width, then 3x twice) and the block's other buffers (4x), bf16; and the KV cache: text and pictures
    of every prompt stay in it from the first step on, 0.5 MB per token (6.5 GB for three pictures of 1024x1024)."""
    prompts = (descriptor.get("call") or {}).get("prompts") or [{"text": 300, "references": []}]
    pictures = [sum(h * w for h, w in p["references"]) for p in prompts]
    prefix = [max(0, int(p["text"]) - n // 4) + n for p, n in zip(prompts, pictures)]  # a picture's tokens replace its slots in the text
    tokens = int(shape[-2]) * int(shape[-1]) + max(300, *prefix)
    cache = sum(prefix) * KV_TOKEN if descriptor.get("kv_cache", True) else 0
    return rows * tokens * WIDTH * 2 * 16 + cache


SPEC = FamilySpec(
    arch=ARCH,
    title=TITLE,
    latent=LatentLayout(kind="image", channels=C.LATENT_CHANNELS, spatial=C.SPATIAL, pixel_multiple=C.PIXEL_MULTIPLE),
    references=False,
    reference_nodes="Text encode with images (Qwen-Image 2.1)",
    token_extras={"qwen_image21.slots": False},
    sampling=_sampling,
    adapter=_adapter,
    inspect=_inspect,
    load_network=_load,
    text=(TextSlot(name="qwen", runtime="decoder_llm", subtype="qwen3vl_8b", options={"recipe": "qwen_image21"}),),
    vae="qwen21",
    lora=_lora,
    lora_component="transformer",
    patch_points=("qwen_image21.pre_blocks", "qwen_image21.block.{i}.post"),
    activation=_activation,
)

register_family(SPEC)
