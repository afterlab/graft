"""The SANA-Video 2.5 family spec (graft_core.family): the joint video-and-sound transformer on the shared Sampler (a joint
latent), the LTX-2.5 video VAE and the MiniMax H3 audio VAE in its own latent spaces, SANA's Qwen3-VL-4B text slot.

Latent: video 128 channels at /32 and 8n+1 frames at 24 fps (the LTX-2.5 VAE's), audio 64 values per latent at 40 per second (the H3
audio VAE's 32 channels of the left, then of the right channel; Graft's `[B, 64, L]`, the model's tokens transposed).

Sampling, flow prediction (`noise - clean`, Graft's velocity), two variants of one network:

- fewstep (the distilled file): 8 or 4 steps on the release's saved video sigmas, the audio on the shared clock (scheduler
  `sana_video25_fewstep`), each step the clean estimate re-noised to the next sigma (sampler `lcm`), no guidance;
- base: 30 steps of `linspace(1, 0, 31)` shifted 12 (video) and 3 (audio) (scheduler `uniform`), the re-noising update with
  eta 0.6 (core's sampler `flow_renoise`), video CFG 3 above sigma 0.85 and then the Sampler's cfg (6) while sigma is in
  [0.5, 1] with CFG rescale 0.7, audio CFG 7 while its sigma is in [0.3, 1], one joint unconditional pass on the empty prompt
  (`sampler.py`).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import graft as g

from graft_core.toolkit.family import FamilySpec, LatentLayout, SamplingDefaults, TextSlot, fitting, fitting_variant, register_family

from graft_ltx.sana25.text import RECIPE_ID, SUBTYPE

ARCH = "sana_video25"
TITLE = "SANA-Video 2.5"
FPS = 24
FRAMES_RULE = "8n+1"
SPATIAL, TEMPORAL = 32, 8
AUDIO_RATE, SAMPLE_RATE = 40.0, 32000
AUDIO_CHANNELS = 64
DURATIONS = (5, 10, 15)  # seconds the release makes
WIDTH, HEIGHT = 1344, 768
VIDEO_VAE_ID, AUDIO_VAE_ID = "sana_video25.video", "sana_video25.audio"
VIDEO = LatentLayout(kind="video", channels=128, spatial=SPATIAL, temporal=TEMPORAL, frames_rule=FRAMES_RULE, pixel_multiple=32, fps=float(FPS))
AUDIO = LatentLayout(kind="audio", channels=AUDIO_CHANNELS, audio_rate=AUDIO_RATE, sample_rate=SAMPLE_RATE)
AV = LatentLayout(kind="av", channels=128, spatial=SPATIAL, temporal=TEMPORAL, frames_rule=FRAMES_RULE, pixel_multiple=32, fps=float(FPS),
                  audio_rate=AUDIO_RATE, sample_rate=SAMPLE_RATE, parts={"video": VIDEO, "audio": AUDIO})

VARIANTS = ("fewstep", "base")
FEWSTEP_WORDS = ("fewstep", "few_step")  # how a file name says few-step (the Sampler's settings; the loader reads the tensors)
FEWSTEP_STEPS, BASE_STEPS = 8, 30
BASE_CFG = 6.0
SHIFTS = {"fewstep": (6.0, 2.0), "base": (12.0, 3.0)}  # video, audio sigma shift
SAMPLERS = {"fewstep": "lcm", "base": "flow_renoise"}
SCHEDULERS = {"fewstep": "sana_video25_fewstep", "base": "uniform"}
CFG_FROM = 0.5  # the base model's guidance stops once the video sigma is below this (one pass from there)


def sampling_block(variant: str) -> dict[str, Any]:
    """The descriptor's `sampling` block of a variant."""
    video, audio = SHIFTS[variant]
    # The video (main) part's shift at the top, where Set flow shift writes; the audio's of its own.
    block: dict[str, Any] = {"kind": "flow", "prediction": "flow", "shift": {"mode": "shift", "shift": video},
                             "per_part": {"audio": {"shift": {"mode": "shift", "shift": audio}}}}
    if variant == "base":
        block["cfg_truncation"] = 1.0 - CFG_FROM
    return block


def defaults(variant: str) -> SamplingDefaults:
    video, audio = SHIFTS[variant]
    steps, cfg = (FEWSTEP_STEPS, 1.0) if variant == "fewstep" else (BASE_STEPS, BASE_CFG)

    def part(shift: float) -> SamplingDefaults:
        return SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "shift", "shift": shift}, steps=steps, cfg=cfg,
                                sampler=SAMPLERS[variant], scheduler=SCHEDULERS[variant], distilled=variant == "fewstep")

    return replace(part(video), per_part={"video": part(video), "audio": part(audio)},
                   cfg_truncation=1.0 - CFG_FROM if variant == "base" else 1.0)


def _sampling(arch: str) -> SamplingDefaults:
    """The family's defaults are the base model's, as the arch spec's block (a file the name does not mark few-step reads as base); the
    loader puts the variant it found in the descriptor."""
    return defaults("base")


# What a Sampler fed by SANA-Video 2.5 is set to: the few-step file's 8 steps (lcm on its saved sigmas, CFG 1), or the base
# file's 30 steps at CFG 6 when the loader says base (a file name without a few-step word reads as base).
g.arch_spec(ARCH, TITLE, latent={"channels": 128, "downscale": SPATIAL, "size_step": 32, "kind": "av", "temporal": TEMPORAL, "frames_rule": FRAMES_RULE,
                                 "audio_rate": AUDIO_RATE, "sample_rate": SAMPLE_RATE,
                                 "parts": {"video": {"channels": 128, "downscale": SPATIAL, "kind": "video", "temporal": TEMPORAL,
                                                     "frames_rule": FRAMES_RULE},
                                           "audio": {"channels": AUDIO_CHANNELS, "downscale": 1, "kind": "audio", "audio_rate": AUDIO_RATE,
                                                     "sample_rate": SAMPLE_RATE}}},
            text_encoder=SUBTYPE, vae=True,
            sampling=fitting(defaults("base"), [fitting_variant("fewstep", defaults("fewstep"), words=list(FEWSTEP_WORDS)),
                                                fitting_variant("base", defaults("base"))]))

g.model_rule("diffusion_model", arch=ARCH, description=f"{TITLE} transformer (video with sound)",
             tensors=[{"name": "video.x_embedder.proj.weight", "shape": [-1, 128, 1, 1, 1]}, {"name": "audio.x_embedder.weight", "shape": [-1, 64]},
                      {"name": "video.attn_res.final_proj.weight", "shape": [1, -1]}])
# SANA's Qwen3-VL-4B-Instruct as released: a Hugging Face folder (two safetensors shards, its tokenizer and config).
g.model_rule("text_encoder", subtype=SUBTYPE, folder=True, files=["config.json", "tokenizer.json"], description="Qwen3-VL-4B-Instruct folder",
             tensors=[{"name": "model.language_model.embed_tokens.weight", "shape": [151936, 2560]},
                      {"name": "model.language_model.layers.35.mlp.down_proj.weight", "shape": [2560, 9728]}])


def _inspect(path: Any) -> Any:
    from graft_ltx.sana25.loaders import inspect

    return inspect(path)


def _load(descriptor: dict) -> Any:
    from graft_ltx.sana25.loaders import load_transformer

    return load_transformer(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_ltx.sana25.loaders import SanaAdapter

    return SanaAdapter(module, device, descriptor)


def _activation(shape: tuple[int, ...], rows: int, descriptor: dict) -> int:
    """About the activation bytes of one call: the video tokens through a layer's widest buffers (a piece of the SwiGLU, the 3 x 4096
    qkv, the Attention Residual sources, the audio stream beside them), bf16: about 26 x 4096 x 2 bytes a token, as measured at 5, 10
    and 15 s (1344x768: 3.5, 6.4 and 9.6 GB)."""
    tokens = 1
    for n in shape[2:]:
        tokens *= int(n)
    return int(rows) * (tokens + 1024) * 4096 * 2 * 26


SPEC = FamilySpec(
    arch=ARCH,
    title=TITLE,
    latent=AV,
    references=False,
    sampling=_sampling,
    adapter=_adapter,
    inspect=_inspect,
    load_network=_load,
    text=(TextSlot(name="qwen", runtime="decoder_llm", subtype=SUBTYPE, options={"recipe": RECIPE_ID}),),
    vae=VIDEO_VAE_ID,
    vaes=(AUDIO_VAE_ID,),
    lora_component="transformer",
    activation=_activation,
)

register_family(SPEC)
