"""The SenseNova U1.6 family: arch `sensenova_u16`, the header rules of its files (single files and the release's folder)
and the family spec. Its pictures are made in pixel space by this family's nodes, which run the denoising loop over the
language model's cache; the shared Sampler refuses the arch. LoRA goes by the network's names and the ComfyUI ones
(lora_keys.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g

from graft_core.families.sensenova_u16 import config as C
from graft_core.family.fitting import fitting
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, register_family

ARCH, TITLE = C.ARCH, C.TITLE
LAYOUT = LatentLayout(kind="image", channels=3, spatial=1, pixel_multiple=C.TOKEN_PIXELS)

_TENSORS = [{"name": "language_model.model.layers.0.self_attn.q_proj_mot_gen.weight", "shape": [-1, -1]},
            {"name": "language_model.model.norm_mot_gen.weight", "shape": [-1]},
            {"name": "fm_modules.fm_head.conv1.weight", "shape": [-1, -1, 3, 3]},
            {"name": "vision_model.embeddings.patch_embedding.weight", "shape": [-1, 3, C.PATCH, C.PATCH]}]

# The release's schedule: 50 euler steps on the uniform times with shift 3, CFG 4. The family's own nodes sample (the Sampler
# refuses it); the block says the same to the app.
SAMPLING = SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "shift", "shift": C.SHIFT}, steps=C.STEPS, cfg=C.CFG, sampler="euler",
                            scheduler="uniform")
g.arch_spec(ARCH, TITLE, sampling=fitting(SAMPLING))
g.category_label("image/sensenova", TITLE)
RULES = [
    g.model_rule("diffusion_model", arch=ARCH, prefixes=["", "diffusion_model.", "model.diffusion_model."], tensors=_TENSORS,
                 description=f"{TITLE} 8B-MoT (text and pictures in one model)"),
    g.model_rule("diffusion_model", arch=ARCH, folder=True, config={"model_type": "neo_chat"}, files=["config.json", "vocab.json"],
                 tensors=_TENSORS, description=f"{TITLE} 8B-MoT folder (the release's shards, config and tokenizer)"),
]


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    raise g.Unsupported(f"{TITLE} makes its pictures in its own nodes (SenseNova text to image, edit, self-correct), not with the Sampler")


def _inspect(path: Path) -> Any:
    from graft_core.families.sensenova_u16.loaders import inspect

    return inspect(path)


def _load(descriptor: dict) -> Any:
    from graft_core.families.sensenova_u16.loaders import load_network

    return load_network(descriptor)


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    from graft_core.families.sensenova_u16.lora_keys import lora

    return lora(arch, base)


SPEC = FamilySpec(
    arch=ARCH,
    title=TITLE,
    latent=LAYOUT,
    sampling=lambda arch: SAMPLING,
    adapter=_adapter,
    rules=RULES,
    inspect=_inspect,
    load_network=_load,
    lora=_lora,
    lora_component="transformer",
    references=False,
    reference_nodes="SenseNova edit",
)

register_family(SPEC)
