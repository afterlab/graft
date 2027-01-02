"""MiniMax H3-Image: arch `h3_image`, its family spec, the VAE (the H3 encoder with a 2-D ViT decoder), the text slot (the
H3 one, families/h3/text.py) and the transformer (the shared MiniMax DiT, families/minimax_dit, with 6 PDD output heads):
the saved 6-step grid, one pass without guidance, one output head per step, LoRA by the release's module names."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g

from graft_core.components.vae.registry import register_vae
from graft_core.families.h3.family import TEXT_SLOT
from graft_core.families.h3_image import config as C
from graft_core.families.h3_image import vae
from graft_core.family.fitting import fitting
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, register_family

ARCH = "h3_image"
TITLE = "MiniMax H3-Image"
LAYOUT = LatentLayout(kind="image", channels=C.LATENT_CHANNELS, spatial=C.SPATIAL, pixel_multiple=C.CANVAS_MULTIPLE)

RULES = [
    g.model_rule("vae", arch="h3_image", capabilities=["encoder"], description="MiniMax H3-Image VAE (3-D encoder, 2-D ViT decoder)",
                 tensors=[{"name": "encoder.down.0.block.0.conv1.weight", "shape": [-1, -1, 3, 3, 3]},
                          {"name": "decoder.x_embedder.weight", "shape": [-1, -1]},
                          {"name": "decoder.proj_out.weight", "shape": [768, -1]}]),
    # The transformer: the 96-wide patch projection, the step-distilled output (6 heads of 96 rows) and the refiner.
    g.model_rule("diffusion_model", arch=ARCH, prefixes=["", "model.diffusion_model.", "diffusion_model."], description=f"{TITLE} transformer",
                 tensors=[{"name": "video_patch_proj.weight", "shape": [-1, 96]}, {"name": "final_layer.video_out.weight", "shape": [576, -1]},
                          {"name": "token_refiner.final_norm.weight"}]),
]


def _sampling(arch: str) -> SamplingDefaults:
    return SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "sigmas", "list": list(C.SIGMAS)}, steps=C.STEPS, cfg=1.0,
                            sampler="euler", scheduler="simple", cfg_mode="none", output_heads=list(C.SIGMAS))


g.arch_spec(ARCH, TITLE, latent={"channels": C.LATENT_CHANNELS, "downscale": C.SPATIAL, "size_step": C.CANVAS_MULTIPLE, "max_pixels": C.MAX_AREA},
            sampling=fitting(_sampling(ARCH)))


def _inspect(path: Path) -> Any:
    from graft_core.families.h3_image.inspect import inspect

    return inspect(path)


def _load(descriptor: dict) -> Any:
    from graft_core.families.h3_image.loaders import load_transformer

    return load_transformer(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.families.h3_image.adapter import H3ImageAdapter

    return H3ImageAdapter(module, device, descriptor)


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    from graft_core.families.h3_image.lora_keys import lora

    return lora(arch, base)


def _activation(shape: tuple[int, ...], rows: int, descriptor: dict) -> int:
    """Peak transient bytes of one call: the packed sequence (2x2 latent rows + about 300 text tokens; references add
    theirs) through the block's widest buffers (the fused 28672-wide SwiGLU input, the 21504-wide qkv), bf16."""
    tokens = (int(shape[-2]) // C.PATCH) * (int(shape[-1]) // C.PATCH) + 300
    return rows * tokens * (28672 + 21504 + 6 * 5376) * 2 * 2


register_vae(vae.VAE_ID, detect=vae.detect, load=vae.LOADER, encode=vae.encode, decode=vae.decode, layout=lambda arch: LAYOUT,
             tile=vae.P.TILE, one_at_a_time=True)

SPEC = FamilySpec(
    arch=ARCH,
    title=TITLE,
    latent=LAYOUT,
    references=True,
    token_extras={"token_tags": 1},  # a token without a tag is text
    sampling=_sampling,
    adapter=_adapter,
    rules=RULES,
    inspect=_inspect,
    load_network=_load,
    text=(TEXT_SLOT,),
    vae=vae.VAE_ID,
    lora=_lora,
    lora_component="transformer",
    patch_points=("minimax_dit.pre_blocks",),
    activation=_activation,
)

register_family(SPEC)
