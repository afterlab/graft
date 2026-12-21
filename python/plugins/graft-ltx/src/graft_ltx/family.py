"""The LTX-2.5 family spec (graft_core.family): the audio-video DiT on the shared Sampler (a joint latent), the
LTV VAEs, the Gemma 4 text encoder (T3) and the shared LoRA engine.

Latent: video 128 channels at /32 and 8n+1 frames, audio 128 values per latent frame at 25 per second; both parts share
one sigma schedule (`shared_schedule`: the reference schedules audio with the video's shift). Sampling: flow prediction
(velocity); the distilled file samples the release's 8 saved sigmas at CFG 1, the second stage at 2x the three last ones;
dev 30 steps on the token-count shift (0.95 at 1024 to 2.05 at 4096 tokens, last sigma stretched to 0.1) at CFG 3 with
LTX-2 guidance (`guidance.py`).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import graft as g

from graft_core.toolkit.family import FamilySpec, SamplingDefaults, TextSlot, fitting, fitting_variant, register_family

from graft_ltx.vae.layout import ARCH, AUDIO, AUDIO_RATE, AV, FRAMES_RULE, SAMPLE_RATE, VIDEO
from graft_ltx.vae.model import VAE_ID

DISTILLED_SIGMAS = (1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875)
STAGE2_SIGMAS = (0.909375, 0.725, 0.421875)
DEV_SHIFT = {"mode": "dynamic", "base_shift": 0.95, "max_shift": 2.05, "base_seq": 1024, "max_seq": 4096, "terminal": 0.1}
VARIANTS = ("distilled", "dev")
DISTILLED_WORD = "distill"  # a file whose name says it is distilled (nodes._variant); any other is dev
DEV_STEPS, DEV_CFG = 30, 3.0


def sampling_block(variant: str) -> dict[str, Any]:
    """The descriptor's `sampling` block of a variant."""
    shift = dict(DEV_SHIFT) if variant == "dev" else {"mode": "sigmas", "list": list(DISTILLED_SIGMAS)}
    return {"kind": "flow", "prediction": "flow", "shift": shift, "shared_schedule": True}


def _sampling(arch: str) -> SamplingDefaults:
    return SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "sigmas", "list": list(DISTILLED_SIGMAS)}, steps=8, cfg=1.0,
                            sampler="euler", scheduler="simple")


# What a Sampler fed by LTX-2.5 is set to: the distilled file's 8 saved sigmas at CFG 1 when the loader or the file name says
# distilled, else dev's 30 steps at CFG 3 (the loader reads any other name as dev).
g.arch_spec(ARCH, "LTX-2.5", latent={"channels": 128, "downscale": 32, "kind": "av", "temporal": 8, "frames_rule": FRAMES_RULE,
                                     "audio_rate": AUDIO_RATE, "sample_rate": SAMPLE_RATE,
                                     "parts": {"video": {"channels": 128, "downscale": 32, "kind": "video", "temporal": 8,
                                                         "frames_rule": FRAMES_RULE},
                                               "audio": {"channels": 128, "downscale": 1, "kind": "audio", "audio_rate": AUDIO_RATE,
                                                         "sample_rate": SAMPLE_RATE}}},
            sampling=fitting(replace(_sampling(ARCH), steps=DEV_STEPS, cfg=DEV_CFG),
                             [fitting_variant("distilled", _sampling(ARCH), words=[DISTILLED_WORD]),
                              fitting_variant("dev", replace(_sampling(ARCH), steps=DEV_STEPS, cfg=DEV_CFG))]))


def _inspect(path: Any) -> Any:
    from graft_ltx.dit.network import inspect_transformer

    return inspect_transformer(path)


def _load(descriptor: dict) -> Any:
    from graft_ltx.loaders import load_ltx_transformer

    return load_ltx_transformer(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.toolkit.sampling import compute_dtype

    from graft_ltx.dit.adapter import LtxAdapter

    return LtxAdapter(module, device, dtype=compute_dtype("flow", module, descriptor), descriptor=descriptor)


def _lora(arch: str, base: Any) -> dict[str, Any]:
    from graft_ltx.lora import lora

    return lora(arch, base)


def _activation(shape: tuple[int, ...], rows: int, descriptor: dict) -> int:
    """About the activation bytes of one call: tokens x width x 2 bytes x ~24 live tensors per row (the FFN is 4x wide)."""
    tokens = 1
    for n in shape[2:]:
        tokens *= int(n)
    return int(rows) * (tokens + 1024) * 4096 * 2 * 24


SPEC = FamilySpec(
    arch=ARCH,
    title="LTX-2.5",
    latent=AV,
    references=False,
    token_extras={"ltx_audio": None, "attention_mask": 1},
    sampling=_sampling,
    adapter=_adapter,
    inspect=_inspect,
    load_network=_load,
    text=(TextSlot(name="text", runtime="gemma", subtype="gemma4u_12b", options={"recipe": "ltx2.gemma"}),),
    vae=VAE_ID,
    lora=_lora,
    lora_component="transformer",
    activation=_activation,
)

register_family(SPEC)
__all__ = ["AUDIO", "SPEC", "VIDEO"]
