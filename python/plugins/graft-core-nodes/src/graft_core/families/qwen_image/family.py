"""The Qwen-Image family spec: a 16-channel latent at /8 packed 2x2, flow sampling (exponential dynamic shift with a
0.02 terminal, true CFG 4, 50 steps), the Qwen2.5-VL-7B text slot, the Wan 2.1 VAE, LoRA by the network's own names,
the patch points for model patches, and the header rules of the transformer files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g

from graft_core.families.qwen_image import config as C
from graft_core.family.fitting import fitting
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, TextSlot, register_family

ARCH = "qwen_image"
TITLE = "Qwen-Image"
LAYERED = f"{ARCH}.layered"
LAYERED_TITLE = "Qwen-Image-Layered"
PATCH_POINTS = ("qwen_image.pre_blocks", "qwen_image.blocks", "qwen_image.post_blocks")

_LATENT = {"channels": C.LATENT_CHANNELS, "downscale": C.SPATIAL, "size_step": C.PIXEL_MULTIPLE, "max_pixels": 1328 * 1328}

_PREFIXES = ["", "model.diffusion_model.", "diffusion_model.", "transformer."]
_SHARED = [{"name": "txt_norm.weight", "shape": [None]}, {"name": "transformer_blocks.0.txt_mod.1.weight", "shape": [None, None]},
           {"name": "img_in.weight", "shape": [None, C.LATENT_CHANNELS * C.PATCH * C.PATCH]}]
# Layered transformers add the layer embedding (rules apply in declaration order: this one first).
g.model_rule("diffusion_model", arch=LAYERED, prefixes=_PREFIXES,
             tensors=[*_SHARED, {"name": "time_text_embed.addition_t_embedding.weight", "shape": [2, None]}],
             description=f"{LAYERED_TITLE} transformer")
# Transformer files (Qwen-Image, 2512; the edit releases share the layout): the text norm and the per-block
# text modulation, which Qwen-Image 2.1 does not have, and the 64-wide packed input. Bare names (diffusers, the GGUF
# releases) or a ComfyUI / diffusers prefix, safetensors or GGUF.
g.model_rule("diffusion_model", arch=ARCH, prefixes=_PREFIXES, tensors=_SHARED, description=f"{TITLE} transformer")


def _sampling(arch: str) -> SamplingDefaults:
    layered = arch == LAYERED or arch.startswith(LAYERED + ".")
    return SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "none"} if layered else dict(C.SHIFT),
                            steps=C.LAYERED_STEPS if layered else C.STEPS, cfg=C.CFG, sampler="euler", scheduler="simple",
                            cfg_mode="true_cfg")


g.arch_spec(ARCH, TITLE, latent=_LATENT, sampling=fitting(_sampling(ARCH)))
# Layered samples layers + 1 frames of one picture as the latent's batch rows; its RGBA VAE (components/vae) has this arch.
g.arch_spec(LAYERED, LAYERED_TITLE, parent=ARCH, latent=_LATENT, sampling=fitting(_sampling(LAYERED)))


def _inspect(path: Path) -> Any:
    from graft_core.families.qwen_image.inspect import inspect

    return inspect(path)


def _load(descriptor: dict) -> Any:
    from graft_core.families.qwen_image.loaders import load_transformer

    return load_transformer(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.families.qwen_image.adapter import QwenImageAdapter

    return QwenImageAdapter(module, device, descriptor)


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    from graft_core.families.qwen_image.lora_keys import lora

    return lora(arch, base)


def _activation(shape: tuple[int, ...], rows: int, descriptor: dict) -> int:
    """Peak transient bytes of one call: the joint sequence (packed image tokens of every frame, the reference tokens
    and about 300 text tokens) through the widest intermediate (the 4x GELU MLP) and the block's other buffers, bf16.
    References are not in the shape: edit models count two 1024x1024 pictures, Layered one condition frame (its latent's
    batch rows are the frames of one sequence)."""
    frame = (int(shape[-2]) // C.PATCH) * (int(shape[-1]) // C.PATCH)
    variant = str(descriptor.get("variant", ""))
    frames = int(shape[0]) if variant == "layered" else 1
    refs = frame if variant == "layered" else 2 * (C.VAE_AREA // 256) if variant.startswith("edit") else 0
    return rows * (frame * frames + refs + 300) * 3072 * 2 * 14


SPEC = FamilySpec(
    arch=ARCH,
    title=TITLE,
    latent=LatentLayout(kind="image", channels=C.LATENT_CHANNELS, spatial=C.SPATIAL, pixel_multiple=C.PIXEL_MULTIPLE),
    variants={LAYERED: LAYERED_TITLE},
    references=True,
    sampling=_sampling,
    adapter=_adapter,
    inspect=_inspect,
    load_network=_load,
    text=(TextSlot(name="qwen", runtime="decoder_llm", subtype="qwen25vl_7b", options={"recipe": "qwen_image"}),),
    vae="wan21",
    lora=_lora,
    lora_component="transformer",
    patch_points=PATCH_POINTS,
    activation=_activation,
)

register_family(SPEC)
