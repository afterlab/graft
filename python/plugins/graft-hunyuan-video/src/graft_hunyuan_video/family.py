"""The HunyuanVideo 1.5 family spec (graft_core.family): T2V and I2V at 480p and 720p on the shared sampler and VAE nodes.

Arch id `hunyuan_video15` for the transformer files (480p / 720p, T2V / I2V, cfg-distilled and step-distilled share one
layout; the variant comes from the file's `model_type` metadata or its name, `config.variant_of`) and the VAE.
Latents: 32 channels, 16x in space, 4n+1 frames -> n+1 latent frames. Sampling: flow matching with the release's static
sigma shift per variant (the loader writes it into the descriptor), Euler, CFG on the velocity (`config.VARIANTS`).
Text: Qwen2.5-VL-7B (recipe `hunyuan15`) plus the byT5 glyph encoder (recipe `hunyuan15.glyph`); I2V adds SigLIP
image tokens. MeanFlow files (time_r_in, the step-distilled I2V release) get the sampler hook `MEANFLOW_HOOK`, which
passes the next sigma of the schedule to every call.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import graft as g

from graft_core.toolkit.family import FamilySpec, LatentLayout, SamplingDefaults, TextSlot, fitting, fitting_variant, register_family
from graft_core.toolkit import sampling as extensions

from graft_hunyuan_video import text  # noqa: F401  (registers the recipes)
from graft_hunyuan_video.config import ARCH, FRAMES_RULE, LATENT_CHANNELS, NAME_WORDS, SPATIAL, TEMPORAL, TITLE, VARIANTS
from graft_hunyuan_video.network import POINTS

LATENT = LatentLayout(kind="video", channels=LATENT_CHANNELS, spatial=SPATIAL, temporal=TEMPORAL, frames_rule=FRAMES_RULE,
                      pixel_multiple=SPATIAL, fps=24.0)
DEFAULT_VARIANT = "480p_t2v"
MEANFLOW_HOOK = "graft.hunyuan_video15.meanflow"


def sampling_block(variant: str) -> dict[str, Any]:
    """The descriptor's `sampling` block of a variant: flow, the release's sigma shift."""
    _title, shift, _cfg, _steps = VARIANTS.get(variant, VARIANTS[DEFAULT_VARIANT])
    return {"kind": "flow", "guidance": False, "shift": {"mode": "shift", "shift": float(shift)}}


def defaults(variant: str) -> tuple[int, float]:
    """(steps, cfg) the release samples a variant with."""
    _title, _shift, cfg, steps = VARIANTS.get(variant, VARIANTS[DEFAULT_VARIANT])
    return steps, cfg


def _sampling(arch: str) -> SamplingDefaults:
    steps, cfg = defaults(DEFAULT_VARIANT)
    return SamplingDefaults(kind="flow", prediction="flow", shift=dict(sampling_block(DEFAULT_VARIANT)["shift"]), steps=steps, cfg=cfg,
                            sampler="euler", scheduler="simple")


def _variant(name: str) -> SamplingDefaults:
    steps, cfg = defaults(name)
    return replace(_sampling(ARCH), steps=steps, cfg=cfg)


# What a Sampler fed by HunyuanVideo 1.5 is set to: the release values of the variant the loader is set to or the file name says.
g.arch_spec(ARCH, TITLE, latent={"channels": LATENT_CHANNELS, "downscale": SPATIAL, "kind": "video", "temporal": TEMPORAL,
                                 "frames_rule": FRAMES_RULE},
            sampling=fitting(_sampling(ARCH), [fitting_variant(name, _variant(name), words=words) for name, words in NAME_WORDS]))


def _inspect(path: Path) -> Any:
    from graft_hunyuan_video.network import inspect

    return inspect(path)


def _load(descriptor: dict) -> Any:
    from graft_hunyuan_video.loaders import load_transformer

    return load_transformer(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.toolkit.sampling import compute_dtype

    from graft_hunyuan_video.adapter import HunyuanVideo15Adapter

    return HunyuanVideo15Adapter(module, device, dtype=compute_dtype("flow", module, descriptor))


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    from graft_hunyuan_video.lora import lora

    return lora(arch, base)


def _activation(shape: tuple[int, ...], rows: int, descriptor: dict) -> int:
    """Bytes of one call: the video tokens plus about 1300 context tokens, 2048 wide, 20 live copies in bf16 (19.5 at most
    measured on the card, 480p and 720p, 49 and 121 frames)."""
    tokens = 1
    for d in shape[2:]:
        tokens *= int(d)
    return int(rows * (tokens + 1300) * 2048 * 2 * 20)


SPEC = FamilySpec(
    arch=ARCH,
    title=TITLE,
    latent=LATENT,
    references=False,
    token_extras={"glyph": None},  # the quoted text's own tokens
    sampling=_sampling,
    adapter=_adapter,
    inspect=_inspect,
    load_network=_load,
    text=(TextSlot(name="qwen", runtime="decoder_llm", subtype="qwen25vl_7b", options={"recipe": text.RECIPE_ID}),
          TextSlot(name="glyph", runtime="byt5", subtype="byt5_small", options={"recipe": text.GLYPH_RECIPE_ID})),
    vae="hunyuan_video15",
    lora=_lora,
    lora_component="transformer",
    patch_points=POINTS,
    activation=_activation,
)

register_family(SPEC)


class MeanFlow:
    """Sampler hook of MeanFlow files: `timestep_r` = the schedule's next sigma (0 after the last step)."""

    def __init__(self, info: Any):
        self.info = info
        self.schedule: list[float] | None = None

    def sigmas(self, sigmas, ms):
        self.schedule = [float(s) for s in sigmas]
        return sigmas

    def kwargs(self, x_in, t, sigma, rows) -> dict[str, Any]:
        import torch

        s = float(torch.as_tensor(sigma).reshape(-1)[0])
        seq = self.schedule if self.schedule is not None else [float(v) for v in self.info.sigmas]
        nxt = 0.0
        if seq:
            i = min(range(len(seq)), key=lambda k: abs(seq[k] - s))
            nxt = seq[i + 1] if i + 1 < len(seq) else 0.0
        return {"timestep_r": torch.tensor([nxt])}


extensions.register_hook(MEANFLOW_HOOK, lambda info, params: MeanFlow(info), title="The MeanFlow schedule")
