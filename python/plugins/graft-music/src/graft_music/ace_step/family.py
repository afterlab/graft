"""ACE-Step 1.5: arch `ace_step` (64-channel audio latents at 25 frames per second, 48 kHz stereo), its header
rules, the VAE in the core VAE registry and the family spec. Sampling runs in this pack's ACE-Step Generate node
(the turbo and base samplers, repaint and cover are ACE-Step's own); the shared Sampler refuses the arch.
"""

from __future__ import annotations

from typing import Any

import graft as g

from graft_core.components.vae.registry import register_vae
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, register_family
from graft_music.ace_step import vae

ARCH = "ace_step"
LM_ARCH = "ace_step_lm"
LAYOUT = LatentLayout(kind="audio", channels=vae.CHANNELS, audio_rate=vae.SAMPLE_RATE / vae.HOP, sample_rate=vae.SAMPLE_RATE)

g.arch_spec(ARCH, "ACE-Step 1.5", latent={"channels": vae.CHANNELS, "downscale": 1, "kind": "audio",
                                         "audio_rate": vae.SAMPLE_RATE / vae.HOP, "sample_rate": vae.SAMPLE_RATE})
g.arch_spec(LM_ARCH, "ACE-Step 5 Hz language model")
g.category_label("music", "Music")
g.category_label("music/ace_step", "ACE-Step")

RULES = [
    g.model_rule("diffusion_model", arch=ARCH, description="ACE-Step 1.5 DiT (turbo, base, sft or XL)",
                 tensors=[{"name": "decoder.proj_in.1.weight", "shape": [-1, 192, 2]},
                          {"name": "detokenizer.special_tokens", "shape": [1, 5, -1]},
                          {"name": "encoder.lyric_encoder.embed_tokens.weight", "shape": [-1, -1]},
                          {"name": "null_condition_emb", "shape": [1, 1, -1]}]),
    g.model_rule("vae", arch=ARCH, capabilities=["encoder"], description="ACE-Step 1.5 audio VAE (Oobleck, diffusers layout)",
                 tensors=[{"name": "encoder.conv1.weight_v", "shape": [-1, 2, 7]},
                          {"name": "encoder.block.4.conv1.weight_v", "shape": [-1, -1, 20]},
                          {"name": "decoder.conv1.weight_v", "shape": [-1, 64, 7]},
                          {"name": "decoder.block.0.conv_t1.weight_v", "shape": [-1, -1, 20]}]),
    g.model_rule("vae", arch=ARCH, capabilities=["encoder"], description="ACE-Step 1.5 audio VAE (Oobleck, stable-audio-tools layout)",
                 tensors=[{"name": "encoder.layers.0.weight_v", "shape": [-1, 2, 7]},
                          {"name": "encoder.layers.5.layers.4.weight_v", "shape": [-1, -1, 20]},
                          {"name": "decoder.layers.0.weight_v", "shape": [-1, 64, 7]},
                          {"name": "decoder.layers.1.layers.1.weight_v", "shape": [-1, -1, 20]}]),
    g.model_rule("text_encoder", arch=ARCH, subtype="qwen3_embedding", folder=True, files=["tokenizer.json"],
                 description="Qwen3-Embedding-0.6B folder (ACE-Step 1.5 text encoder)",
                 tensors=[{"name": "embed_tokens.weight", "shape": [151669, -1]}]),
    g.model_rule("llm", arch=LM_ARCH, folder=True, files=["tokenizer.json"], description="ACE-Step 5 Hz language model folder",
                 tensors=[{"name": "model.embed_tokens.weight", "shape": [217204, -1]}]),
]


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    raise g.Unsupported("ACE-Step samples with its own sampler: use the ACE-Step Generate node")


register_vae(vae.VAE_ID, detect=vae.detect, load=vae.LOADER, encode=vae.encode, decode=vae.decode, layout=lambda arch: LAYOUT)

SPEC = FamilySpec(
    arch=ARCH,
    title="ACE-Step 1.5",
    latent=LAYOUT,
    sampling=lambda arch: SamplingDefaults(kind="flow", prediction="flow", cfg_mode="none"),
    adapter=_adapter,
    rules=RULES,
    vae=vae.VAE_ID,
)

register_family(SPEC)
