"""Sampling nodes: Sampler, SamplerAdvanced and SetFlowShift (node-catalog.md section 2, rules in 4.4)."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.mask.crop import KIND as CROP
from graft_core.sampling.extensions import region_of
from graft_core.sampling.model_sampling import BASE_SHIFT, MAX_SHIFT
from graft_core.sampling.run import Request, sample
from graft_core.sampling.samplers import SAMPLERS
from graft_core.sampling.schedulers import SCHEDULERS



def _common_inputs() -> list[In]:
    return [
        In("model", "Model<A>"),
        In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>", optional=True),
        In("latent", "Latent<A>"),
        In("seed", "Seed", default=g.seed("random"), widget=g.w.seed()),
        In("steps", "Int", default=28, min=1, max=200, widget=g.w.slider()),
        In("cfg", "Float", label="CFG", default=6.0, min=0.0, max=30.0, step=0.1,
           description="Classifier-free guidance scale; 1 runs one pass (FLUX takes its guidance from the conditioning)."),
        In("sampler", "String", default="euler", choices=list(SAMPLERS)),
        In("scheduler", "String", default="normal", choices=list(SCHEDULERS)),
        In("denoise", "Float", default=1.0, min=0.0, max=1.0, step=0.01),
        In("cfg_rescale", "Float", label="CFG Rescale", default=0.0, min=0.0, max=1.0, step=0.01, advanced=True,
           description="CFG rescale (phi): pull the guided prediction back to the conditional one's spread."),
        In("region", f"Opaque<{CROP}>", optional=True, advanced=True,
           description="Where this latent sits in a larger picture (a crop from Crop to mask): control maps and adapter "
                       "masks given for the whole picture are cut to it."),
    ]


_RESOURCES = {"type_params": {"A": g.arch()}, "device": "gpu", "models": ["model"], "chain": True, "cache": "disk"}


@g.node(
    id="Sampler",
    version="1.1",
    title="Sampler",
    category="sampling",
    keywords=["KSampler", "ksampler", "sample", "denoise", "txt2img", "img2img"],
    description="Denoise a latent with a model and conditioning (SDXL eps / v / v-ztsnr, FLUX flow).",
    inputs=_common_inputs(),
    outputs=[Out("latent", "Latent<A>")],
    comfy=g.comfy(
        "KSampler",
        inputs={"latent_image": "latent", "sampler_name": "sampler"},
        outputs=["latent"],
        widgets=["seed", "~control_after_generate", "steps", "cfg", "sampler", "scheduler", "denoise"],
    ),
    **_RESOURCES,
)
def sampler(ctx: g.Context, *, model, positive, negative, latent, seed, steps, cfg, sampler, scheduler, denoise, cfg_rescale,
            region) -> dict:
    req = Request(seed=seed, steps=steps, cfg=cfg, sampler=sampler, scheduler=scheduler, denoise=denoise, cfg_rescale=cfg_rescale)
    return {"latent": sample(ctx, model=model, positive=positive, negative=negative, latent=latent, req=req, region=region_of(region))}


@g.node(
    id="SamplerAdvanced",
    version="1.1",
    title="Sampler (advanced)",
    category="sampling/advanced",
    keywords=["KSamplerAdvanced", "ksampler advanced", "start at step", "leftover noise"],
    description="Sampler over a slice of the step schedule: start and end step, optional initial noise, "
                "and the latent at the end step with its leftover noise for chaining samplers.",
    inputs=[
        *_common_inputs(),
        In("add_noise", "Bool", default=True, widget=g.w.toggle(), description="Off when the latent already carries noise."),
        In("start_step", "Int", default=0, min=0, max=10000),
        In("end_step", "Int", default=10000, min=0, max=10000),
        In("return_leftover_noise", "Bool", default=False, widget=g.w.toggle(),
           description="Stop at the end step's noise level instead of denoising to the end."),
    ],
    outputs=[Out("latent", "Latent<A>")],
    comfy=g.comfy(
        "KSamplerAdvanced",
        inputs={"latent_image": "latent", "noise_seed": "seed", "sampler_name": "sampler", "start_at_step": "start_step",
                "end_at_step": "end_step", "return_with_leftover_noise": "return_leftover_noise"},
        outputs=["latent"],
        widgets=["add_noise", "seed", "~control_after_generate", "steps", "cfg", "sampler", "scheduler", "start_step",
                 "end_step", "return_leftover_noise"],
    ),
    **_RESOURCES,
)
def sampler_advanced(ctx: g.Context, *, model, positive, negative, latent, seed, steps, cfg, sampler, scheduler, denoise,
                     cfg_rescale, region, add_noise, start_step, end_step, return_leftover_noise) -> dict:
    req = Request(seed=seed, steps=steps, cfg=cfg, sampler=sampler, scheduler=scheduler, denoise=denoise, cfg_rescale=cfg_rescale,
                  add_noise=add_noise, start_step=start_step, end_step=end_step, return_leftover_noise=return_leftover_noise)
    return {"latent": sample(ctx, model=model, positive=positive, negative=negative, latent=latent, req=req, region=region_of(region))}


@g.node(
    id="SetFlowShift",
    version="1.0",
    title="Set flow shift",
    category="sampling/schedulers",
    keywords=["ModelSamplingFlux", "ModelSamplingSD3", "flow shift", "sigma shift"],
    description="Override a FLUX model's time shift: dynamic (mu linear in image tokens from base_shift at 256 "
                "to max_shift at 4096) or fixed (mu = shift at every size). Changes the descriptor only.",
    type_params={"A": g.arch(bound="flux1")},
    inputs=[
        In("model", "Model<A>"),
        In("mode", "String", default="dynamic", choices=["dynamic", "fixed"]),
        In("base_shift", "Float", default=BASE_SHIFT, min=-4.0, max=8.0, step=0.01),
        In("max_shift", "Float", default=MAX_SHIFT, min=-4.0, max=8.0, step=0.01),
        In("shift", "Float", default=MAX_SHIFT, min=-4.0, max=8.0, step=0.01, description="mu when the mode is fixed."),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    models=["model"],
)
def set_flow_shift(ctx: g.Context, *, model, mode, base_shift, max_shift, shift) -> dict:
    if mode not in ("dynamic", "fixed"):
        raise g.UserError(f"mode must be dynamic or fixed, got {mode!r}")
    shift_block = ({"mode": "dynamic", "base_shift": float(base_shift), "max_shift": float(max_shift)} if mode == "dynamic"
                   else {"mode": "fixed", "mu": float(shift)})
    descriptor = dict(model.descriptor)
    descriptor["sampling"] = {**(descriptor.get("sampling") or {}), "kind": "flow", "shift": shift_block}
    return {"model": g.ModelHandle(descriptor=descriptor, key=model.key, arch=model.arch)}
