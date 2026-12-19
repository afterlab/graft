"""Variation seed and LoRA strength schedule nodes (PS): sampler hooks on the model (`sampling.extensions.with_hook`)."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.family import descriptor as d
from graft_core.sampling import extensions
from graft_core.sampling.ext.schedule import lora as lora_schedule
from graft_core.sampling.ext.schedule import variation

extensions.register_hook(variation.HOOK, variation.factory, title="Variation seed")
extensions.register_hook(lora_schedule.HOOK, lora_schedule.factory, title="LoRA strength schedule")


@g.node(
    id="VariationSeed",
    version="1.0",
    title="Variation seed",
    category="sampling/advanced",
    keywords=["variation seed", "variation strength", "subseed", "seed variation", "similar images", "noise blend"],
    description="Small changes to a picture you like: the sampler's starting noise is blended (spherical interpolation) "
                "from its own seed towards the noise of the variation seed. Strength 0 gives exactly the sampler's seed, 1 "
                "the variation seed's noise; about 0.05 to 0.3 keeps the composition. Noise added during sampling by "
                "ancestral and SDE samplers still comes from the sampler's seed.",
    type_params={"A": g.arch()},
    inputs=[
        In("model", "Model<A>"),
        In("variation_seed", "Seed", default=g.seed("random"), widget=g.w.seed()),
        In("strength", "Float", default=0.1, min=0.0, max=1.0, step=0.01, description="Share of the second noise, 0 to 1."),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    models=["model"],
)
def variation_seed(ctx: g.Context, *, model: g.ModelHandle, variation_seed: int, strength: float) -> dict:
    params = {"seed": int(variation_seed), "strength": float(strength)}
    return {"model": d.derive(model, **extensions.with_hook(model.descriptor, variation.HOOK, **params))}


@g.node(
    id="LoraStrengthSchedule",
    version="1.0",
    title="LoRA strength schedule",
    category="loaders/lora",
    keywords=["lora schedule", "lora keyframes", "lora strength per step", "scheduled lora", "lora fade", "hook keyframes"],
    description="Change LoRA strengths during sampling. Keyframes are when: multiplier pairs; when is a step number, or a "
                "fraction of the steps when written with a point (0.5); a keyframe applies after that step, and before the "
                "first one the multiplier is 1. \"0: 1, 0.5: 0\" uses the LoRAs for the first half only, \"0: 0, 0.3: 1\" "
                "leaves them out of the first 30%. lora names one LoRA file (empty: every LoRA on the model). Each change "
                "of multiplier re-applies the LoRAs once, so a few keyframes cost little.",
    type_params={"A": g.arch()},
    inputs=[
        In("model", "Model<A>"),
        In("keyframes", "String", default="0: 1, 0.5: 0"),
        In("lora", "String", default="", advanced=True, description="LoRA file name (without folder); empty schedules every LoRA."),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    models=["model"],
)
def lora_strength_schedule(ctx: g.Context, *, model: g.ModelHandle, keyframes: str, lora: str = "") -> dict:
    try:
        frames = lora_schedule.parse_keyframes(keyframes)
    except ValueError as exc:
        raise g.UserError(str(exc)) from None
    if not (model.descriptor.get("patches") or []):
        ctx.log.warning("the model has no LoRA yet; LoRAs added after this node are scheduled too")
    params = {"keyframes": [list(f) for f in frames], "lora": str(lora or "")}
    return {"model": d.derive(model, **extensions.with_hook(model.descriptor, lora_schedule.HOOK, **params))}
