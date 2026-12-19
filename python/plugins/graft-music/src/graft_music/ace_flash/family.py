"""ACE Music V1 Flash: archs `ace_flash` (the DiT folder and the audio decoder; 128-channel latents at 25 frames per second,
48 kHz stereo) and `ace_flash_lm` (the looped language-model folders: bf16, int8, int4, fp8, mxfp8), their header rules,
the audio decoder in the core VAE registry (decode only) and the family spec. Generation runs in this pack's own nodes.
"""

from __future__ import annotations

from typing import Any

import graft as g

from graft_core.components.vae.registry import register_vae
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, register_family
from graft_music.ace_flash import decoder, loader

ARCH = "ace_flash"
LM_ARCH = "ace_flash_lm"
RATE = 48000
FPS = 25
LAYOUT = LatentLayout(kind="audio", channels=128, audio_rate=FPS, sample_rate=RATE)

g.arch_spec(ARCH, "ACE Music V1 Flash", latent={"channels": 128, "downscale": 1, "kind": "audio", "audio_rate": FPS,
                                                "sample_rate": RATE})
g.arch_spec(LM_ARCH, "ACE Music V1 Flash language model")
g.category_label("music", "Music")
g.category_label("music/ace_flash", "ACE Music Flash")

RULES = [
    g.model_rule("llm", arch=LM_ARCH, folder=True, files=["tokenizer.json", "loop/weights.safetensors"],
                 description="ACE Music V1 Flash language-model folder (lm, lm-int8, lm-int4, lm-fp8 or lm-mxfp8)",
                 tensors=[{"name": "model.language_model.embed_tokens.weight", "shape": [280845, -1]}]),
    g.model_rule("diffusion_model", arch=ARCH, folder=True, files=["config.json", "tokenizer/tokenizer.json"],
                 description="ACE Music V1 Flash DiT folder (flow transformer, caption and lyrics encoders, tokenizer)",
                 tensors=[{"name": "model.embeddings.ace_music_token_embed.weight", "shape": [32768, -1]},
                          {"name": "lyrics_encoder.embed_tokens.weight", "shape": [-1, -1]}]),
    g.model_rule("vae", arch=ARCH, description="ACE Music V1 Flash audio decoder (spectral, 48 kHz stereo)",
                 tensors=[{"name": "bottleneck_block.conv1.weight", "shape": [-1, 128]},
                          {"name": "output_conv.weight", "shape": [2, 7, 7, -1]},
                          {"name": "decoder_stream.0.transposed_conv.weight", "shape": [-1, 4, 4, -1]}]),
]


def _detect(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any] | None:
    if "bottleneck_block.conv1.weight" in shapes and "output_conv.weight" in shapes and "pre_split_block.conv1.weight" in shapes:
        return {"label": "ACE Music Flash decoder", "arch": ARCH}
    return None


def _encode(module: Any, waveform: Any, **_: Any) -> Any:
    raise g.Unsupported("the ACE Music V1 Flash audio decoder has no encoder")


def _decode(module: Any, samples: Any, *, check: Any = None, **_: Any) -> Any:
    import torch

    out = [module.decode(s.transpose(0, 1).float(), check=check).T for s in samples]
    return torch.stack(out)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    raise g.Unsupported("ACE Music V1 Flash samples in its own nodes: use ACE Flash Generate")


register_vae(loader.VAE_ID, detect=_detect, load=loader.DECODER_LOADER, encode=_encode, decode=_decode, layout=lambda arch: LAYOUT)

SPEC = FamilySpec(arch=ARCH, title="ACE Music V1 Flash", latent=LAYOUT,
                  sampling=lambda arch: SamplingDefaults(kind="flow", prediction="flow", cfg_mode="none"),
                  adapter=_adapter, rules=RULES, vae=loader.VAE_ID)
register_family(SPEC)
del decoder
