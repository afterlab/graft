"""Stable Audio 3: arch `stable_audio` (256-channel audio latents, 4096x at 44.1 kHz stereo), its header rules, the SAME
autoencoder in the core VAE registry and the family spec. Sampling runs in this pack's Stable Audio 3 Generate node (the
release's ping-pong sampler and log-SNR schedule); the shared Sampler refuses the arch. LoRA files apply through Load LoRA.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g

from graft_core.components.vae.registry import register_vae
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, register
from graft_core.loras import targets as t
from graft_music.stable_audio3 import dit, vae

ARCH = vae.ARCH

LAYOUT = LatentLayout(kind="audio", channels=vae.CHANNELS, audio_rate=vae.SAMPLE_RATE / vae.RATIO, sample_rate=vae.SAMPLE_RATE)

g.arch_spec(ARCH, "Stable Audio 3", latent={"channels": vae.CHANNELS, "downscale": 1, "kind": "audio",
                                           "audio_rate": vae.SAMPLE_RATE / vae.RATIO, "sample_rate": vae.SAMPLE_RATE})
g.category_label("music/stable_audio3", "Stable Audio 3")

RULES = [
    g.model_rule("diffusion_model", arch=ARCH, prefixes=list(dit.DIT_PREFIXES), description="Stable Audio 3 DiT (small music, small sfx, medium; distilled or base)",
                 tensors=[{"name": "transformer.rotary_pos_emb.inv_freq", "shape": [-1]},
                          {"name": "transformer.memory_tokens", "shape": [-1, -1]},
                          {"name": "transformer.layers.0.to_scale_shift_gate", "shape": [-1]},
                          {"name": "transformer.layers.0.to_local_embed.0.weight", "shape": [-1, -1]}]),
    g.model_rule("vae", arch=ARCH, capabilities=["encoder"], prefixes=["pretransform.model.", ""],
                 description="Stable Audio 3 SAME autoencoder (small or large; its own file or inside a checkpoint)",
                 tensors=[{"name": "bottleneck.running_std", "shape": [1]},
                          {"name": "encoder.layers.0.transformers.0.self_attn.to_qkv.weight", "shape": [-1, -1]},
                          {"name": "decoder.layers.3.transformers.0.self_attn.to_qkv.weight", "shape": [-1, -1]}]),
]


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    raise g.Unsupported("Stable Audio 3 samples with its own sampler: use the Stable Audio 3 Generate node")


def _shapes(base: Path) -> dict[str, tuple[int, ...]]:
    from graft_core.loading.meta import empty_module
    from graft_core.loading.state_dict import read_header

    header, _ = read_header(base)
    shapes = {k: tuple(v.shape) for k, v in header.items()}
    cfg = dit.config_from_shapes(shapes)
    return t._cached(("shapes", "stable_audio", tuple(sorted(cfg.items(), key=str))),
                     lambda: t.weight_shapes(empty_module(lambda: dit.Network(cfg))))


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    if base is None:
        return {}

    def build() -> Any:
        return t.direct_index("transformer", _shapes(base), wrapper="dit")

    return {"model": t._cached(t._model_key(ARCH, base), build)}


register_vae(vae.VAE_ID, detect=vae.detect, load=vae.LOADER, encode=vae.encode, decode=vae.decode, layout=lambda arch: LAYOUT)

SPEC = FamilySpec(
    arch=ARCH,
    title="Stable Audio 3",
    latent=LAYOUT,
    sampling=lambda arch: SamplingDefaults(kind="flow", prediction="flow", cfg_mode="none"),
    adapter=_adapter,
    rules=RULES,
    vae=vae.VAE_ID,
    lora=_lora,
    lora_component="transformer",
)

register(SPEC)
