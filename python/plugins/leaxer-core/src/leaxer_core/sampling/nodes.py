"""Sampling nodes. The declaration below is the reference shape; the nodes lane implements it."""

from __future__ import annotations

import leaxer as lx
from leaxer import In, Out


@lx.node(
    id="Sampler",
    version="1.0",
    title="Sampler",
    category="sampling",
    description="Denoise a latent with a model and conditioning (SDXL eps / v / v-ztsnr, FLUX flow).",
    type_params={"A": lx.arch()},
    inputs=[
        In("model", "Model<A>"),
        In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>", optional=True),
        In("latent", "Latent<A>"),
        In("seed", "Seed", default=lx.seed("random"), widget=lx.w.seed()),
        In("steps", "Int", default=28, min=1, max=200, widget=lx.w.slider()),
        In("cfg", "Float", default=6.0, min=0.0, max=30.0, step=0.1),
        In("sampler", "String", default="euler", choices=lx.SAMPLERS),
        In("scheduler", "String", default="normal", choices=lx.SCHEDULERS),
        In("denoise", "Float", default=1.0, min=0.0, max=1.0, step=0.01),
        In("cfg_rescale", "Float", default=0.0, min=0.0, max=1.0, advanced=True),
    ],
    outputs=[Out("latent", "Latent<A>")],
    device="gpu",
    models=["model"],
    chain=True,
    cache="disk",
    comfy=lx.comfy(
        "KSampler",
        inputs={"latent_image": "latent", "sampler_name": "sampler"},
        outputs=["latent"],
        widgets=["seed", "~control_after_generate", "steps", "cfg", "sampler", "scheduler", "denoise"],
    ),
)
def sampler(ctx: lx.Context, **inputs) -> dict:
    raise NotImplementedError("nodes lane: sampler")
