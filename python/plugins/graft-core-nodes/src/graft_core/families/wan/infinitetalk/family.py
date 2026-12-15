"""The InfiniteTalk family spec `wan21.infinitetalk`: the Wan 2.1 VAE latent (16 channels, 4n+1 frames), flow sampling
with the release's defaults (generate_infinitetalk.py: shift 7 at 480p, 11 at 720p; 40 steps; text guidance 5, audio
guidance 4; 25 fps; 81-frame clips with 9 motion frames), the umT5-XXL text slot, LoRA by the Wan names, and the header
rules of the InfiniteTalk / MultiTalk files (model patches: `audio_proj` and the per-block audio cross-attention) and of
a Wan file with the audio branch merged in."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g

from graft_core.families.wan import config as C
from graft_core.families.wan.family import PATCH_POINTS, TEXT_SLOT, _activation
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, register

ARCH = "wan21.infinitetalk"
TITLE = "InfiniteTalk (Wan 2.1 I2V 14B)"
SHIFT, SHIFT_720, STEPS, CFG, AUDIO_CFG, FPS = 7.0, 11.0, 40, 5.0, 4.0, 25.0
CLIP_FRAMES, MOTION_FRAMES, MULTITALK_MOTION_FRAMES = 81, 9, 25
NEGATIVE_PROMPT = ("bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall "
                   "gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, "
                   "poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three "
                   "legs, many people in the background, walking backwards")

g.arch_spec(ARCH, TITLE, parent="wan21")
_PREFIXES = ["", "model.diffusion_model.", "diffusion_model."]
_AUDIO = [{"name": "audio_proj.proj1.weight", "shape": [None, None]}, {"name": "audio_proj.proj1_vf.weight", "shape": [None, None]},
          {"name": "blocks.0.audio_cross_attn.q_linear.weight", "shape": [None, None]},
          {"name": "blocks.0.audio_cross_attn.kv_linear.weight", "shape": [None, None]}]
PATCH_RULES = [g.model_rule("model_patch", arch=ARCH, prefixes=[""], description="InfiniteTalk / MultiTalk audio branch (Wan 2.1 I2V 14B)",
                            tensors=_AUDIO)]
RULES = [g.model_rule("diffusion_model", arch=ARCH, prefixes=_PREFIXES, description="Wan 2.1 I2V 14B with the InfiniteTalk audio branch",
                      tensors=[*_AUDIO, {"name": "patch_embedding.weight", "shape": [None, 36, 1, 2, 2]}])]


def _sampling(arch: str) -> SamplingDefaults:
    return SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "shift", "shift": SHIFT}, steps=STEPS, cfg=CFG, sampler="euler",
                            scheduler="simple")


def sampling_block(shift: float = SHIFT) -> dict:
    return {"kind": "flow", "prediction": "flow", "shift": {"mode": "shift", "shift": shift}}


def _load(descriptor: dict) -> Any:
    from graft_core.families.wan.infinitetalk.loaders import load_infinitetalk

    return load_infinitetalk(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.families.wan.infinitetalk.adapter import InfiniteTalkAdapter

    return InfiniteTalkAdapter(module, device, descriptor)


def _inspect(path: Path) -> Any:
    from graft_core.families.wan.infinitetalk.loaders import base_info

    return base_info(path)


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    """The Wan vocabulary on the base network's modules (LoRAs for InfiniteTalk, such as the step-distillation ones, are
    Wan 2.1 I2V 14B LoRAs; the audio branch is not a target); modulation offsets skipped as for Wan."""
    if base is None:
        return {}
    from graft_core.families.wan.infinitetalk.loaders import base_info
    from graft_core.families.wan.lora_keys import MODULATION, VOCAB
    from graft_core.families.wan.network import WanModel
    from graft_core.loading.meta import empty_module
    from graft_core.loras import targets as t
    from graft_core.loras.vocab import vocab_index

    cfg = base_info(base).config
    shapes = t._cached(("shapes", "wan", cfg), lambda: t.weight_shapes(empty_module(lambda: WanModel(cfg))))

    def build() -> Any:
        index = vocab_index("transformer", shapes, VOCAB, live="reference")
        index.mark_absent([f"blocks.{i}.modulation" for i in range(cfg.num_layers)] + ["head.modulation"], MODULATION)
        return index

    return {"model": t._cached(t._model_key(ARCH, base), build)}


SPEC = FamilySpec(
    arch=ARCH,
    title=TITLE,
    latent=LatentLayout(kind="video", channels=C.WAN21_LATENT["channels"], spatial=8, temporal=4, frames_rule=C.FRAMES_RULE, pixel_multiple=16),
    sampling=_sampling,
    adapter=_adapter,
    rules=RULES,
    inspect=_inspect,
    load_network=_load,
    text=(TEXT_SLOT,),
    vae="wan21",
    lora=_lora,
    lora_component="transformer",
    patch_points=PATCH_POINTS,
    activation=_activation,
)
register(SPEC)
