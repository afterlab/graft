"""The MOSS-Image family spec (graft_core.family): the 5B single-stream DiT on the FLUX.2 VAE's 128-channel latent, the
Qwen3.5-9B decoder-LLM text slot, flow matching at model time sigma with the static sigma shift 5 (OpenMOSS
`MOSSImageScheduler`, shift 5.0), Euler 50 steps CFG 3 with the unconditional side skipping block 22 (the release's
`uncond_skip_layers=(22,)`), LoRA on the fused network. Base, SFT and Kromoss share the arch; the Kromoss DMD LoRAs sample
in 8 (or 4) steps at CFG 1 (templates)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import graft as g

from graft_core.families.moss import text  # noqa: F401  (registers the recipe LoadTextEncoder sizes the encoder by)
from graft_core.families.moss.network import POINTS
from graft_core.family.fitting import fitting
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, TextSlot, register_family

ARCH = "moss"
SHIFT = 5.0
UNCOND_SKIP = (22,)
STEPS, CFG = 50, 3.0

_PREFIXES = ["model.diffusion_model.", "diffusion_model.", ""]
RULES = [
    g.model_rule("diffusion_model", arch=ARCH, prefixes=_PREFIXES, description="MOSS-Image DiT (5B single stream, Comfy-Org layout)",
                 tensors=[{"name": "shared_block_modulation.weight"}, {"name": "video_head_modulation.weight"},
                          {"name": "video_embedder.weight", "shape": [None, 128]}, {"name": "layers.0.proj.qkv.*"}]),
    g.model_rule("diffusion_model", arch=ARCH, prefixes=_PREFIXES, description="MOSS-Image DiT (vendor names, split q/k/v)",
                 tensors=[{"name": "shared_block_modulation.weight"}, {"name": "video_head_modulation.weight"},
                          {"name": "video_embedder.weight", "shape": [None, 128]}, {"name": "layers.0.proj.q.weight"}]),
    g.model_rule("lora", arch=ARCH, prefixes=["diffusion_model.", "transformer.", ""], description="MOSS-Image LoRA (split q/k/v)",
                 tensors=[{"name": "layers.0.proj.q.*"}]),
    g.model_rule("lora", arch=ARCH, prefixes=["diffusion_model.", "transformer.", ""], description="MOSS-Image LoRA (fused qkv)",
                 tensors=[{"name": "layers.0.proj.qkv.*"}]),
    g.model_rule("lora", arch=ARCH, description="MOSS-Image LoRA (kohya names)", tensors=[{"name": "lora_unet_layers_0_proj_*"}]),
]


def sampling_block(uncond_skip: tuple[int, ...] = UNCOND_SKIP) -> dict[str, Any]:
    """The descriptor's sampling block: rectified flow, sigma shift 5, standard CFG whose unconditional side skips blocks."""
    return {"kind": "flow", "prediction": "flow", "guidance": False, "shift": {"mode": "shift", "shift": SHIFT},
            "cfg_mode": "standard", "uncond_skip_layers": [int(i) for i in uncond_skip]}


def _sampling(arch: str) -> SamplingDefaults:
    return SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "shift", "shift": SHIFT}, steps=STEPS, cfg=CFG, sampler="euler",
                            scheduler="simple", cfg_mode="standard", uncond_skip_layers=UNCOND_SKIP)


g.arch_spec(ARCH, "MOSS-Image", latent={"channels": 128, "downscale": 16, "max_pixels": 2048 * 2048}, sampling=fitting(_sampling(ARCH)))


def _inspect(path: Path) -> Any:
    from graft_core.families.moss.inspect import inspect_file

    return inspect_file(path)


def _load(descriptor: dict) -> Any:
    from graft_core.families.moss.loaders import load_dit

    return load_dit(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.families.moss.adapter import MossAdapter

    return MossAdapter(module, device, descriptor)


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    from graft_core.families.moss.lora_keys import lora

    return lora(arch, base)


def _activation(shape: tuple[int, ...], rows: int, descriptor: dict) -> int:
    """Peak activations of one call: the items run one at a time, so one item's sequence (latent cells + up to ~1000 text
    tokens + as many reference cells again) through one block in bf16 (qkv, the 16384-wide MLP pair, situ, residuals)."""
    tokens = int(shape[-2]) * int(shape[-1])
    return int((2 * tokens + 1024) * (3 * 3072 + 3 * 16384 + 4 * 3072) * 2 + math.prod(shape) * 4 * rows)


SPEC = FamilySpec(
    arch=ARCH,
    title="MOSS-Image",
    latent=LatentLayout(kind="image", channels=128, spatial=16, pixel_multiple=16),
    references=True,
    sampling=_sampling,
    adapter=_adapter,
    rules=RULES,
    inspect=_inspect,
    load_network=_load,
    text=(TextSlot(name="qwen", runtime="decoder_llm", subtype="qwen35_9b", options={"recipe": "moss"}),),
    vae="flux2",
    lora=_lora,
    lora_component="transformer",
    patch_points=POINTS,
    activation=_activation,
)

register_family(SPEC)
