"""The Wan S2V family spec `wan21.s2v`: the Wan 2.1 VAE latent (16 channels, 4n+1 frames), flow sampling with the
release's defaults (wan_s2v_14B.py: shift 3 for 480p as its generate.py recommends, 40 steps, guide 4.5, 16 fps), the
umT5-XXL text slot, LoRA by the network's own names (the Wan vocabulary), the header rule of the S2V DiT and the
wav2vec2 audio encoder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g

from graft_core.families.wan import config as C
from graft_core.families.wan import rules as R
from graft_core.families.wan.family import PATCH_POINTS, TEXT_SLOT, _activation
from graft_core.family.fitting import fitting
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, register_family

ARCH = "wan21.s2v"
TITLE = "Wan 2.2 S2V 14B"
SHIFT, STEPS, CFG, FPS = 3.0, 40, 4.5, 16.0
NEGATIVE_PROMPT = ("画面模糊，最差质量，画面模糊，细节模糊不清，情绪激动剧烈，手快速抖动，字幕，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，"
                   "畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")

RULES = [R.S2V]
# The large encoder (S2V's) and the base one (InfiniteTalk's) share a layout: the width tells them apart.
AUDIO_RULES = [g.model_rule("audio_encoder", subtype=subtype, prefixes=["", "wav2vec2."], description=f"{what} speech encoder",
                            tensors=[{"name": "feature_extractor.conv_layers.0.conv.weight", "shape": [None, 1, None]},
                                     {"name": "encoder.layers.0.attention.q_proj.weight", "shape": [None, None]},
                                     {"name": "feature_projection.projection.weight", "shape": [width, None]}])
               for subtype, width, what in (("wav2vec2_large", 1024, "wav2vec2 large"), ("wav2vec2_base", 768, "wav2vec2 base"),
                                            ("wav2vec2", None, "wav2vec2"))]


def _sampling(arch: str) -> SamplingDefaults:
    return SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "shift", "shift": SHIFT}, steps=STEPS, cfg=CFG, sampler="uni_pc",
                            scheduler="simple")


g.arch_spec(ARCH, TITLE, parent="wan21", sampling=fitting(_sampling(ARCH)))


def sampling_block() -> dict:
    return {"kind": "flow", "prediction": "flow", "shift": {"mode": "shift", "shift": SHIFT}}


def _load(descriptor: dict) -> Any:
    from graft_core.families.wan.s2v.loaders import load_s2v

    return load_s2v(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.families.wan.s2v.adapter import S2VAdapter

    return S2VAdapter(module, device, descriptor)


def _inspect(path: Path) -> Any:
    from graft_core.families.wan.s2v.loaders import inspect

    return inspect(path)[0]


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    if base is None:
        return {}
    from graft_core.families.wan.lora_keys import _IMAGE_NAMES, IMAGE_BRANCH, MODULATION, VOCAB
    from graft_core.families.wan.s2v.loaders import inspect
    from graft_core.families.wan.s2v.network import WanS2VModel
    from graft_core.loading.meta import empty_module
    from graft_core.loras import targets as t
    from graft_core.loras.vocab import vocab_index

    cfg = inspect(base)[1]
    shapes = t._cached(("shapes", ARCH, cfg), lambda: t.weight_shapes(empty_module(lambda: WanS2VModel(cfg))))

    def build() -> Any:  # as the Wan index: modulation offsets skipped; S2V has no CLIP image branch
        n = cfg.base.num_layers
        index = vocab_index("transformer", shapes, VOCAB, live="reference")
        index.mark_absent([f"blocks.{i}.modulation" for i in range(n)] + ["head.modulation"], MODULATION)
        index.mark_absent([f"blocks.{i}.{x}" for i in range(n) for x in _IMAGE_NAMES], IMAGE_BRANCH)
        return index

    return {"model": t.cached_index(ARCH, base, build)}


def _call_bytes(shape: tuple[int, ...], rows: int, descriptor: dict) -> int:
    """Peak transient bytes of one call: the clip's latent frames, the reference picture's and the packed motion frames'
    (about two more), and the two model times of the modulation (the step's and zero) on top of the Wan network's."""
    return int(1.15 * _activation((*shape[:2], int(shape[2]) + 3, *shape[3:]), rows, descriptor))


SPEC = FamilySpec(
    arch=ARCH,
    title=TITLE,
    latent=LatentLayout(kind="video", channels=C.WAN21_LATENT["channels"], spatial=8, temporal=4, frames_rule=C.FRAMES_RULE, pixel_multiple=16,
                        fps=FPS),
    references=False,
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
    activation=_call_bytes,
)
register_family(SPEC)
