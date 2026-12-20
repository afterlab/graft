"""The Z-Image family spec (graft_core.family): flow sampling with the release's sigma shift, the
Qwen3-4B decoder-LLM text slot, the FLUX.1 KL autoencoder, LoRA on the fused network, and the registry header rules."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import graft as g

from graft_core.families.zimage import text  # noqa: F401  (registers the text recipe LoadTextEncoder sizes the encoder by)
from graft_core.families.zimage.config import BASE_WORD, OFFICIAL_BASE, TURBO_WORDS, VARIANTS
from graft_core.family.fitting import fitting, variant as fitting_variant
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, TextSlot, register_family

ARCH = "zimage"

# Header rules: tensors every Z-Image file keeps unquantised (pad tokens, per-head q norm 128 wide, 30 layers of a
# 3840-wide model; Lumina 2 shares the names but has 2304-wide, 96-wide-head layers). Original and diffusers naming.
_COMMON = [{"name": "x_pad_token", "shape": [1, 3840]}, {"name": "cap_pad_token", "shape": [1, 3840]},
           {"name": "layers.29.attention_norm1.weight", "shape": [3840]}]
for _q in ("q_norm", "norm_q"):
    g.model_rule("diffusion_model", arch=ARCH, prefixes=["model.diffusion_model.", "diffusion_model."],
                 tensors=[*_COMMON, {"name": f"noise_refiner.0.attention.{_q}.weight", "shape": [128]}],
                 description="Z-Image DiT (S3-DiT, 30 layers, 3840 wide)")
g.model_rule("lora", arch=ARCH, prefixes=["diffusion_model.", "base_model.model.diffusion_model.", "transformer.", ""],
             tensors=[{"name": "layers.0.attention.to_q.lora_A.default.weight", "shape": [-1, 3840]},
                      {"name": "context_refiner.0.attention.to_q.lora_A.default.weight", "shape": [-1, 3840]}],
             description="Z-Image LoRA (PEFT, split q/k/v)")
g.model_rule("lora", arch=ARCH, prefixes=["diffusion_model.", "base_model.model.diffusion_model.", "transformer.", ""],
             tensors=[{"name": "layers.0.attention.to_q.lora_A.weight", "shape": [-1, 3840]},
                      {"name": "context_refiner.0.attention.to_q.lora_A.weight", "shape": [-1, 3840]}],
             description="Z-Image LoRA (diffusers, split q/k/v)")
g.model_rule("lora", arch=ARCH, tensors=[{"name": "lora_unet_layers_0_attention_to_q.lora_down.weight", "shape": [-1, 3840]},
                                         {"name": "lora_unet_context_refiner_0_attention_to_q.lora_down.weight", "shape": [-1, 3840]}],
             description="Z-Image LoRA (kohya)")
g.model_rule("lora", arch=ARCH, tensors=[{"name": "lora_unet_layers_0_attention_qkv.lora_down.weight", "shape": [-1, 3840]},
                                         {"name": "lora_unet_context_refiner_0_attention_qkv.lora_down.weight", "shape": [-1, 3840]}],
             description="Z-Image LoRA (kohya, fused qkv)")


def sampling_block(variant: str, *, cfg_normalization: float = 0.0, cfg_truncation: float = 1.0) -> dict[str, Any]:
    """The descriptor's sampling block: rectified flow, the variant's static sigma shift, CFG computed from the conditional side."""
    return {"kind": "flow", "prediction": "flow", "guidance": False, "shift": {"mode": "shift", "shift": VARIANTS[variant]["shift"]},
            "cfg_mode": "from_cond", "cfg_normalization": float(cfg_normalization), "cfg_truncation": float(cfg_truncation)}


def _sampling(arch: str) -> SamplingDefaults:
    v = VARIANTS["turbo"]
    return SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "shift", "shift": v["shift"]}, guidance_embed=False,
                            steps=v["steps"], cfg=v["cfg"], sampler="euler", scheduler="simple", cfg_mode="from_cond")


def _variant(name: str) -> SamplingDefaults:
    v = VARIANTS[name]
    return replace(_sampling(ARCH), steps=v["steps"], cfg=v["cfg"])


# What a Sampler fed by Z-Image is set to: Turbo's, or Base's when the loader or the file name says Base (config.variant_of).
g.arch_spec(ARCH, "Z-Image", latent={"channels": 16, "downscale": 8, "size_step": 16, "max_pixels": 2048 * 2048},
            sampling=fitting(_sampling(ARCH), [fitting_variant("turbo", _variant("turbo"), words=TURBO_WORDS),
                                               fitting_variant("base", _variant("base"), pattern=f"{BASE_WORD}|{OFFICIAL_BASE}")]))


def _load(descriptor: dict) -> Any:
    from graft_core.families.zimage.loaders import load_dit

    return load_dit(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.families.zimage.adapter import ZImageAdapter
    from graft_core.sampling.models import compute_dtype

    return ZImageAdapter(module, device, dtype=compute_dtype("flow", module, descriptor))


def _inspect(path: Path) -> Any:
    from graft_core.families.zimage.checkpoint import inspect

    return inspect(path)


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    from graft_core.families.zimage.lora import lora

    return lora(arch, base)


def _activation(shape: tuple[int, ...], rows: int, descriptor: dict) -> int:
    """Peak activations of one call: per row, the joint sequence (image tokens + up to 512 caption tokens) through one
    block in bf16 (qkv, the SwiGLU hidden pair, norms and residuals; attention is memory-efficient SDPA)."""
    h, w = int(shape[-2]), int(shape[-1])
    tokens = (h // 2) * (w // 2) + 512
    return int(rows * tokens * (3840 * 10 + 10240 * 3) * 2)


SPEC = FamilySpec(
    arch=ARCH,
    title="Z-Image",
    latent=LatentLayout(kind="image", channels=16, spatial=8, pixel_multiple=16),
    references=False,
    sampling=_sampling,
    adapter=_adapter,
    inspect=_inspect,
    load_network=_load,
    text=(TextSlot(name="qwen", runtime="decoder_llm", subtype="qwen3_4b", options={"recipe": "zimage"}),),
    vae="kl",
    lora=_lora,
    lora_component="transformer",
    patch_points=("zimage.noise_refiner.block.<i>.post", "zimage.context_refiner.block.<i>.post", "zimage.pre_layers",
                  "zimage.layers.block.<i>.post"),
    activation=_activation,
)

register_family(SPEC)
