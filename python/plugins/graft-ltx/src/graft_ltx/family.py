"""LTX-2.x architecture declaration: the latent layouts the VAEs produce (video 128 channels, /32, 8n+1 frames; audio 25 latent
frames per second) so the generic VAE nodes know the pixel multiple. The DiT, text connectors and sampling join this spec."""

from __future__ import annotations

from typing import Any

import graft as g

from graft_core.family.registry import FamilySpec, SamplingDefaults, register

from graft_ltx.vae.layout import ARCH, AUDIO, AUDIO_RATE, AV, FRAMES_RULE, SAMPLE_RATE, VIDEO
from graft_ltx.vae.model import VAE_ID

g.arch_spec(ARCH, "LTX-2.5", latent={"channels": 128, "downscale": 32, "kind": "av", "temporal": 8, "frames_rule": FRAMES_RULE,
                                     "audio_rate": AUDIO_RATE, "sample_rate": SAMPLE_RATE,
                                     "parts": {"video": {"channels": 128, "downscale": 32, "kind": "video", "temporal": 8,
                                                         "frames_rule": FRAMES_RULE},
                                               "audio": {"channels": 128, "downscale": 1, "kind": "audio", "audio_rate": AUDIO_RATE,
                                                         "sample_rate": SAMPLE_RATE}}})


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    raise g.Unsupported("sampling with LTX-2.5 is not available in this build yet")


SPEC = FamilySpec(
    arch=ARCH,
    title="LTX-2.5",
    latent=AV,
    sampling=lambda arch: SamplingDefaults(kind="flow", prediction="flow", cfg_mode="none"),
    adapter=_adapter,
    vae=VAE_ID,
)

register(SPEC)
__all__ = ["AUDIO", "SPEC", "VIDEO"]
