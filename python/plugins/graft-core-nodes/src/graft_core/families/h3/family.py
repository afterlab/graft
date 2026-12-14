"""MiniMax H3 (video with sound): arch `h3`, its family spec and the VAE pair.

The video VAE (24 channels, /16 in space, `17n+5` -> `5n+2` frames) and the audio VAE (32 kHz stereo, 40 latents/s,
64 channels channel-major) register in the VAE registry from here, so `LoadVAE`, `VAEEncode` and `VAEDecode` (and the
audio twins) serve them without naming H3. The text slot (Qwen3-VL-32B read at layer 50, `text.py`) serves LoadTextEncoder and
TextEncodeMiniMaxH3. Sampling settles with the DiT.
"""

from __future__ import annotations

from typing import Any

import graft as g

from graft_core.components.vae.registry import register_vae
from graft_core.families.h3 import audio_vae, video_vae
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, TextSlot, register

FRAMES_RULE = "17n+5->5n+2"
# Qwen3-VL-32B read at layer 50 (recipe "minimax_h3" in text.py, registered with the H3 nodes; kept out of this module so
# the family registers without importing the text runtime). H3-Image uses the same slot.
TEXT_SLOT = TextSlot("qwen", "decoder_llm", "qwen3vl_32b_h3", {"recipe": "minimax_h3"})
VIDEO = LatentLayout(kind="video", channels=24, spatial=16, temporal=4, frames_rule=FRAMES_RULE, pixel_multiple=32)
AUDIO = LatentLayout(kind="audio", channels=64, audio_rate=40.0, sample_rate=audio_vae.SAMPLE_RATE)
LAYOUT = LatentLayout(kind="av", channels=24, spatial=16, temporal=4, frames_rule=FRAMES_RULE, pixel_multiple=32, audio_rate=40.0,
                      sample_rate=audio_vae.SAMPLE_RATE, parts={"video": VIDEO, "audio": AUDIO})

g.arch_spec("h3", "MiniMax H3", latent={"channels": 24, "downscale": 16, "kind": "av", "temporal": 4, "frames_rule": FRAMES_RULE,
                                        "audio_rate": 40.0, "sample_rate": audio_vae.SAMPLE_RATE,
                                        "parts": {"video": {"channels": 24, "downscale": 16, "kind": "video", "temporal": 4,
                                                            "frames_rule": FRAMES_RULE},
                                                  "audio": {"channels": 64, "downscale": 1, "kind": "audio", "audio_rate": 40.0,
                                                            "sample_rate": audio_vae.SAMPLE_RATE}}})

RULES = [
    g.model_rule("vae", arch="h3", capabilities=["encoder"], description="MiniMax H3 video VAE (3-D encoder, ViT decoder)",
                 tensors=[{"name": "encoder.down.0.block.0.conv1.weight", "shape": [-1, -1, 3, 3, 3]},
                          {"name": "decoder.x_embedder.weight", "shape": [-1, -1]},
                          {"name": "decoder.proj_out.weight", "shape": [3072, -1]}]),
    g.model_rule("vae", arch="h3", capabilities=["encoder"], description="MiniMax H3 audio VAE (32 kHz stereo)",
                 tensors=[{"name": "pre_block.attn.qkv.weight", "shape": [-1, -1]},
                          {"name": "dec_in_proj.weight", "shape": [-1, -1, 1]},
                          {"name": "decoder.conv_pre.weight", "shape": [-1, -1, 7]}]),
]


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    raise g.Unsupported("sampling with MiniMax H3 is not available in this build yet")


register_vae(video_vae.VAE_ID, detect=video_vae.detect, load=video_vae.LOADER, encode=video_vae.encode, decode=video_vae.decode,
             layout=lambda arch: VIDEO)
register_vae(audio_vae.VAE_ID, detect=audio_vae.detect, load=audio_vae.LOADER, encode=audio_vae.encode, decode=audio_vae.decode,
             layout=lambda arch: AUDIO)

SPEC = FamilySpec(
    arch="h3",
    title="MiniMax H3",
    latent=LAYOUT,
    sampling=lambda arch: SamplingDefaults(kind="flow", prediction="flow", cfg_mode="none"),
    adapter=_adapter,
    rules=RULES,
    text=(TEXT_SLOT,),
    vae=video_vae.VAE_ID,
)

register(SPEC)
