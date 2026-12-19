"""YuE2 (lyrics and style to a song through an ABC plan): arch `yue2`, its model rules, family spec and VAE.

The language model is a Hugging Face style folder (`config.json` with `model_type` yue2, `model.safetensors`,
`qwen.tiktoken`); the VAE is the single `model.safetensors` of the YuE2-Vae folder, which also serves Load VAE and the
audio VAE nodes. Latents are the raw VAE latents `[B, 64, frames]`, 25 frames per second, decoding to 48 kHz stereo.
"""

from __future__ import annotations

from typing import Any

import graft as g

from graft_core.components.vae.registry import register_vae
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, register_family
from graft_music.yue2 import vae

ARCH = "yue2"
MODEL_KIND = "music_model"
LAYOUT = LatentLayout(kind="audio", channels=64, spatial=1, audio_rate=25.0, sample_rate=vae.SAMPLE_RATE)

g.arch_spec(ARCH, "YuE2", latent={"channels": 64, "downscale": 1, "kind": "audio", "audio_rate": 25.0, "sample_rate": vae.SAMPLE_RATE})
g.category_label("music", "Music")
g.category_label("music/yue2", "YuE2")

_VAE_TENSORS = [{"name": "decoder.layers.0.weight_v", "shape": [-1, 64, 7]},
                {"name": "decoder.layers.1.layers.1.weight_v", "shape": [-1, -1, 12]},
                {"name": "decoder.layers.6.layers.1.weight_v", "shape": [-1, -1, 4]}]
RULES = [
    g.model_rule(MODEL_KIND, arch=ARCH, folder=True, config={"model_type": "yue2"}, files=["qwen.tiktoken"],
                 tensors=[{"name": "model.layers.0.nar_self_attn.q_proj.weight", "shape": [-1, -1]}, {"name": "llm2vae.weight", "shape": [-1, -1]}],
                 description="YuE2 music language model (AR + NAR mixture of transformers)"),
    g.model_rule("vae", arch=ARCH, capabilities=["encoder"], tensors=_VAE_TENSORS + [{"name": "encoder.layers.0.weight_v", "shape": [-1, 2, 7]}],
                 description="YuE2 VAE (Oobleck, 48 kHz stereo)"),
    g.model_rule("vae", arch=ARCH, tensors=_VAE_TENSORS, description="YuE2 VAE decoder (Oobleck, 48 kHz stereo)"),
]


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    raise g.Unsupported("YuE2 latents come from the YuE2 nodes (plan, semantic tokens, synthesize), not from the Sampler")


register_vae(vae.VAE_ID, detect=vae.detect, load=vae.LOADER, encode=vae.encode, decode=vae.decode, layout=lambda arch: LAYOUT)

SPEC = FamilySpec(arch=ARCH, title="YuE2", latent=LAYOUT,
                  sampling=lambda arch: SamplingDefaults(kind="flow", prediction="flow", steps=32, cfg_mode="none"),
                  adapter=_adapter, rules=RULES, vae=vae.VAE_ID)
register_family(SPEC)
