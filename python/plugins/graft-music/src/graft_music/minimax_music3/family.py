"""MiniMax Music 3: arch `minimax_music3`, its model rules, family spec and the Flow-VAE decoder in the VAE registry.

Three single files (the layout Comfy-Org repacks the release in): the text encoder (global + local LLM and the
tokenizer, `text_encoders/`), the DiT (flow transformer + condition encoder, `diffusion_models/`) and the Flow-VAE
decoder ("dav", `vae/`). Latents are `[B, 128, frames]` (two folded 64-channel streams), 44,100 / 512 frames per
second, decoding to 44.1 kHz stereo.
"""

from __future__ import annotations

from typing import Any

import graft as g

from graft_core.components.vae.registry import register_vae
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, register_family
from graft_music.minimax_music3 import protocol as p
from graft_music.minimax_music3 import vocoder

ARCH = "minimax_music3"
LAYOUT = LatentLayout(kind="audio", channels=p.LATENT_CHANNELS, spatial=1, audio_rate=p.LATENT_RATE, sample_rate=p.SAMPLE_RATE)

g.arch_spec(ARCH, "MiniMax Music 3", latent={"channels": p.LATENT_CHANNELS, "downscale": 1, "kind": "audio", "audio_rate": p.LATENT_RATE,
                                              "sample_rate": p.SAMPLE_RATE})
g.category_label("music", "Music")
g.category_label("music/minimax_music3", "MiniMax Music 3")

RULES = [
    g.model_rule("text_encoder", arch=ARCH, tensors=[{"name": "model.audio_decoder.projection.weight", "shape": [-1, -1]},
                                                    {"name": "model.audio_extra_embedding.weight", "shape": [-1, -1]}],
                 description="MiniMax Music 3 language models (global 8B + local RVQ decoder) with their tokenizer"),
    g.model_rule("diffusion_model", arch=ARCH, tensors=[{"name": "diffusion_transformer.preprocess_conv.weight", "shape": [-1, -1, 1]},
                                                       {"name": "latent_conditioners.0.weight", "shape": [-1, -1, 3]}],
                 description="MiniMax Music 3 flow-matching transformer with its condition encoder"),
    g.model_rule("vae", arch=ARCH, tensors=[{"name": "dec_in_proj.weight", "shape": [-1, 64, 1]},
                                           {"name": "decoder.model.0.weight_v", "shape": [-1, -1, 7]}],
                 description="MiniMax Music 3 Flow-VAE decoder (44.1 kHz stereo)"),
    g.model_rule("vae", arch=ARCH, tensors=[{"name": "dec_in_proj.weight", "shape": [-1, 64, 1]},
                                           {"name": "blocks.0.conv_t1.weight_v", "shape": [-1, -1, 16]},
                                           {"name": "snake_out.alpha", "shape": [1, -1, 1]}],
                 description="MiniMax Music 3 Flow-VAE decoder, diffusers names (44.1 kHz stereo)"),
]


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    raise g.Unsupported("MiniMax Music 3 latents come from its own nodes (generate, synthesize), not from the Sampler")


register_vae(vocoder.VAE_ID, detect=vocoder.detect, load=vocoder.LOADER, encode=vocoder.encode, decode=vocoder.decode,
             layout=lambda arch: LAYOUT)

SPEC = FamilySpec(arch=ARCH, title="MiniMax Music 3", latent=LAYOUT,
                  sampling=lambda arch: SamplingDefaults(kind="flow", prediction="flow", steps=p.FLOW_STEPS, cfg_mode="none"),
                  adapter=_adapter, rules=RULES, vae=vocoder.VAE_ID)
register_family(SPEC)
