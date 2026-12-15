"""The Wan Animate family spec `wan21.animate`: the Wan 2.1 VAE latent, flow sampling with the release's defaults
(wan_animate_14B.py and animate.py: shift 5, 20 steps, guide 1 (CFG only for expression control), 77-frame segments
at 30 fps; the release samples with DPM++, dpmpp_2m here), the umT5-XXL text slot, the CLIP image tokens and the
I2V conditioning channels through the Wan adapter, LoRA by the network's own names (the relight LoRA is a ComfyUI-layout
Wan LoRA), the header rule of the Animate DiT."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g

from graft_core.families.wan import config as C
from graft_core.families.wan.family import PATCH_POINTS, TEXT_SLOT, _activation
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, register

ARCH = "wan21.animate"
TITLE = "Wan 2.2 Animate 14B"
SHIFT, STEPS, CFG, FPS = 5.0, 20, 1.0, 30.0
SEGMENT = 77  # frames per segment (4n+1)
PROMPT = "视频中的人在做动作"  # the release's default prompt ("the person in the video is moving")

# Animate-2 (diffusers' Wan-Animate-2 pipeline and scheduler config: DPM++ flow, shift 5, 40 steps, guide 3, 81-frame
# segments at 24 fps, the reference prompt "人物动作的参考视频", "reference video of the person's motion")
ARCH2 = "wan21.animate2"
TITLE2 = "Wan 2.2 Animate-2 14B"
SHIFT2, STEPS2, CFG2, FPS2 = 5.0, 40, 3.0, 24.0
SEGMENT2 = 81
REF_PROMPT2 = "人物动作的参考视频"

g.arch_spec(ARCH, TITLE, parent="wan21")
g.arch_spec(ARCH2, TITLE2, parent="wan21")
_PREFIXES = ["", "model.diffusion_model.", "diffusion_model."]
RULES = [g.model_rule("diffusion_model", arch=ARCH, prefixes=_PREFIXES, description="Wan 2.2 Animate DiT (character animation)",
                      tensors=[{"name": "pose_patch_embedding.weight", "shape": [None, 16, 1, 2, 2]},
                               {"name": "motion_encoder.dec.direction.weight", "shape": [None, None]},
                               {"name": "face_adapter.fuser_blocks.0.linear2.weight", "shape": [None, None]},
                               {"name": "patch_embedding.weight", "shape": [None, 36, 1, 2, 2]}])]
RULES2 = [g.model_rule("diffusion_model", arch=ARCH2, prefixes=_PREFIXES, description="Wan 2.2 Animate-2 DiT (in-context motion transfer)",
                       tensors=[{"name": "blocks.0.block.self_attn.q.weight", "shape": [None, None]},
                                {"name": "blocks.0.block.cross_attn.k_img.weight", "shape": [None, None]},
                                {"name": "patch_embedding.weight", "shape": [None, 36, 1, 2, 2]}])]


def _sampling(arch: str) -> SamplingDefaults:
    return SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "shift", "shift": SHIFT}, steps=STEPS, cfg=CFG, sampler="dpmpp_2m",
                            scheduler="simple")


def _sampling2(arch: str) -> SamplingDefaults:
    return SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "shift", "shift": SHIFT2}, steps=STEPS2, cfg=CFG2,
                            sampler="dpmpp_2m", scheduler="simple")


def sampling_block(shift: float = SHIFT) -> dict:
    return {"kind": "flow", "prediction": "flow", "shift": {"mode": "shift", "shift": shift}}


def _load(descriptor: dict) -> Any:
    from graft_core.families.wan.animate.loaders import load_animate

    return load_animate(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.families.wan.adapter import CONCAT_KEY, WanAdapter

    class AnimateAdapter(WanAdapter):
        """The Wan adapter; a latent crop the conditioning channels do not match is refused as a size error (regional
        conditioning then runs that area on the whole latent)."""

        def __call__(self, x_in, t, entries, extra=None):
            y = next(((e.extras or {}).get(CONCAT_KEY) for e in entries if (e.extras or {}).get(CONCAT_KEY) is not None), None)
            if y is not None and tuple(y.shape[-2:]) != tuple(x_in.shape[-2:]):
                raise RuntimeError(f"Sizes of tensors must match: conditioning {tuple(y.shape[-2:])}, latent {tuple(x_in.shape[-2:])}")
            return super().__call__(x_in, t, entries, extra)

    return AnimateAdapter(module, device, descriptor)


def _inspect(path: Path) -> Any:
    from graft_core.families.wan.animate.loaders import inspect

    return inspect(path)[0]


def _load2(descriptor: dict) -> Any:
    from graft_core.families.wan.animate.loaders import load_animate2

    return load_animate2(descriptor)


def _inspect2(path: Path) -> Any:
    from graft_core.families.wan.animate.loaders import inspect2

    return inspect2(path)[0]


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    if base is None:
        return {}
    from graft_core.families.wan.animate.loaders import inspect
    from graft_core.families.wan.animate.network import WanAnimateModel
    from graft_core.families.wan.lora_keys import MODULATION, VOCAB
    from graft_core.loading.meta import empty_module
    from graft_core.loras import targets as t
    from graft_core.loras.vocab import vocab_index

    cfg = inspect(base)[1]
    shapes = t._cached(("shapes", ARCH, cfg), lambda: t.weight_shapes(empty_module(lambda: WanAnimateModel(cfg))))

    def build() -> Any:
        index = vocab_index("transformer", shapes, VOCAB, live="reference")
        index.mark_absent([f"blocks.{n}.modulation" for n in range(cfg.base.num_layers)] + ["head.modulation"], MODULATION)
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


# Animate-2 LoRA: none are published; the network's names (blocks.N.block.*) are not in the Wan vocabulary, so the spec
# has no LoRA index.
SPEC2 = FamilySpec(
    arch=ARCH2,
    title=TITLE2,
    latent=LatentLayout(kind="video", channels=C.WAN21_LATENT["channels"], spatial=8, temporal=4, frames_rule=C.FRAMES_RULE, pixel_multiple=16),
    sampling=_sampling2,
    adapter=_adapter,
    rules=RULES2,
    inspect=_inspect2,
    load_network=_load2,
    text=(TEXT_SLOT,),
    vae="wan21",
    lora_component="transformer",
    patch_points=(PATCH_POINTS[0], PATCH_POINTS[2]),  # pre / post blocks (the blocks run with the reference keys)
    activation=_activation,
)
register(SPEC2)
