"""MiniMax H3-Image: arch `h3_image`, its family spec and VAE (the H3 encoder with a 2-D ViT decoder) and its text slot (the H3
one, families/h3/text.py). Sampling settles with the DiT."""

from __future__ import annotations

from typing import Any

import graft as g

from graft_core.components.vae.registry import register_vae
from graft_core.families.h3.family import TEXT_SLOT
from graft_core.families.h3_image import vae
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, register

LAYOUT = LatentLayout(kind="image", channels=24, spatial=16, pixel_multiple=32)

g.arch_spec("h3_image", "MiniMax H3-Image", latent={"channels": 24, "downscale": 16})

RULES = [
    g.model_rule("vae", arch="h3_image", capabilities=["encoder"], description="MiniMax H3-Image VAE (3-D encoder, 2-D ViT decoder)",
                 tensors=[{"name": "encoder.down.0.block.0.conv1.weight", "shape": [-1, -1, 3, 3, 3]},
                          {"name": "decoder.x_embedder.weight", "shape": [-1, -1]},
                          {"name": "decoder.proj_out.weight", "shape": [768, -1]}]),
]


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    raise g.Unsupported("sampling with MiniMax H3-Image is not available in this build yet")


register_vae(vae.VAE_ID, detect=vae.detect, load=vae.LOADER, encode=vae.encode, decode=vae.decode, layout=lambda arch: LAYOUT)

SPEC = FamilySpec(
    arch="h3_image",
    title="MiniMax H3-Image",
    latent=LAYOUT,
    sampling=lambda arch: SamplingDefaults(kind="flow", prediction="flow", cfg_mode="none"),
    adapter=_adapter,
    rules=RULES,
    text=(TEXT_SLOT,),
    vae=vae.VAE_ID,
)

register(SPEC)
