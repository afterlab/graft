"""The Wan family specs: `wan21` (the 16-channel Wan 2.1 VAE latent: Wan 2.1 T2V / I2V / FLF2V and the Wan 2.2 A14B
experts) and `wan22` (the 48-channel Wan 2.2 VAE latent: TI2V 5B). Video latents of 4n+1 frames, flow sampling with the
release's sigma shift per variant (`config.VARIANTS`), the A14B expert hand-off, the umT5-XXL text slot, LoRA by the
network's own names, the patch points for model patches and the header rules of the DiT files."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import graft as g

from graft_core.families.wan import config as C
from graft_core.families.wan import rules as R
from graft_core.families.wan.humo.config import VARIANTS as HUMO
from graft_core.family.fitting import fitting
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, TextSlot, register_family

PATCH_POINTS = ("wan.pre_blocks", "wan.blocks", "wan.post_blocks")
TEXT_SLOT = TextSlot(name="t5", runtime="umt5", subtype="umt5_xxl", options={"recipe": "wan_umt5"})

# LoRA files by the network's width (1.3B 1536, 14B / A14B 5120: wan21; TI2V 5B 3072: wan22): the release names with
# lora_down / lora_A (ComfyUI, musubi-tuner, lightx2v), kohya's underscored names and diffusers' names.
_LORA_NAMES = (("blocks.0.self_attn.q.lora_down.weight", ["diffusion_model.", "model.diffusion_model."]),
               ("blocks.0.self_attn.q.lora_A.weight", ["diffusion_model.", "model.diffusion_model.", "base_model.model."]),
               ("lora_unet_blocks_0_self_attn_q.lora_down.weight", []),
               ("blocks.0.attn1.to_q.lora_A.weight", ["transformer.", "diffusion_model."]))
LORA_RULES = [g.model_rule("lora", arch=arch, subtype=size, prefixes=prefixes or None, description=f"Wan LoRA ({label}, width {dim})",
                           tensors=[{"name": name, "shape": [None, dim]}])
              for arch, size, label, dim in (("wan21", "wan1_3b", "1.3B", R.SMALL), ("wan21", "wan14b", "14B", R.LARGE),
                                             ("wan22", "wan5b", "5B", R.TI2V)) for name, prefixes in _LORA_NAMES]


def _sampling(arch: str) -> SamplingDefaults:
    v = C.sampling_of(arch)
    d = SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "shift", "shift": v.shift}, steps=v.steps, cfg=v.cfg,
                         sampler="uni_pc", scheduler="simple", experts=None if v.experts is None else [dict(e) for e in v.experts])
    # HuMo files are Wan 2.1 networks that sample with their own release's steps and text guidance (its loader writes the shift).
    if humo := HUMO.get(arch):
        return replace(d, steps=humo.steps, cfg=humo.scale_t)
    return d


# What a Sampler fed by Wan is set to: each variant's release values (a family root: those of its first variant).
g.arch_spec("wan21", "Wan 2.1", latent=dict(C.WAN21_LATENT), sampling=fitting(_sampling("wan21")))
g.arch_spec("wan22", "Wan 2.2 TI2V", latent=dict(C.WAN22_LATENT), sampling=fitting(_sampling("wan22")))
for _v in C.VARIANTS.values():
    g.arch_spec(_v.arch, _v.title, parent=_v.arch.split(".")[0], sampling=fitting(_sampling(_v.arch)))


def _load(descriptor: dict) -> Any:
    from graft_core.families.wan.loaders import load_dit

    return load_dit(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.families.wan.adapter import WanAdapter

    return WanAdapter(module, device, descriptor)


def _inspect(path: Path) -> Any:
    from graft_core.families.wan.inspect import inspect

    return inspect(path)


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    from graft_core.families.wan.lora_keys import lora

    return lora(arch, base)


def _activation(shape: tuple[int, ...], rows: int, descriptor: dict) -> int:
    """Peak transient bytes of one call: the video tokens through the feed-forward (bf16) and the float32 residual stream
    and modulation of a block. SCAIL-2 also runs the reference picture (one latent frame) and the driving video at half size. TI2V with a
    start picture has a model time per token: the six modulation rows of a block are then one per token, in float32, twice."""
    frames = int(shape[2])
    if descriptor.get("model_type") == "scail2":
        frames = 1 + frames + frames / 4
    tokens = int(frames * (int(shape[-2]) // 2) * (int(shape[-1]) // 2))
    dim, ffn = int(descriptor.get("dim") or 5120), int(descriptor.get("ffn_dim") or 13824)
    per_token = descriptor.get("model_type") == "ti2v" and (descriptor.get("call") or {}).get("masked")
    return rows * tokens * (ffn * 2 * 2 + dim * 4 * 6 + (2 * 6 * dim * 4 if per_token else 0))


def _spec(arch: str, title: str, latent: dict, vae: str) -> FamilySpec:
    return FamilySpec(
        arch=arch,
        title=title,
        variants={v.arch: v.title for v in C.VARIANTS.values() if v.arch.startswith(arch + ".")},
        latent=LatentLayout(kind="video", channels=latent["channels"], spatial=latent["downscale"], temporal=4, frames_rule=C.FRAMES_RULE,
                            pixel_multiple=latent["downscale"] * 2, fps=C.FPS[arch]),
        references=False,
        sampling=_sampling,
        adapter=_adapter,
        rules=[r for r in R.PLAIN if r["arch"] == arch],
        inspect=_inspect,
        load_network=_load,
        text=(TEXT_SLOT,),
        vae=vae,
        lora=_lora,
        lora_component="transformer",
        patch_points=PATCH_POINTS,
        activation=_activation,
    )


WAN21 = _spec("wan21", "Wan 2.1", C.WAN21_LATENT, "wan21")
WAN22 = _spec("wan22", "Wan 2.2 TI2V", C.WAN22_LATENT, "wan22")
register_family(WAN21)
register_family(WAN22)
