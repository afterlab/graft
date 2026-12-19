"""Guidance nodes (NAG, PAG, SLG, SAG, APG, CFG-Zero*, TCFG, Mahiro, FreSca, Perp-Neg, FreeU) and Model sampling override.

The model nodes add a sampler hook to the model descriptor (`extensions.with_hook`, applied by every Sampler run of that
model); NAG and Perp-Neg put their extra conditioning on the positive entries' extras. The methods are in `methods.py`.
"""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.family.registry import find_family
from graft_core.sampling import settings
from graft_core.sampling.ext.guiders import methods
from graft_core.sampling.ext.guiders.site import layer_test
from graft_core.sampling.extensions import with_hook
from graft_core.sampling.model_sampling import BASE_SHIFT, MAX_SHIFT

methods.register_all()

CATEGORY = "sampling/guidance"
_MODEL = {"type_params": {"A": g.arch()}, "outputs": [Out("model", "Model<A>")], "device": "cpu", "models": ["model"]}


def _hooked(model: g.ModelHandle, hook_id: str, **params) -> dict:
    return {"model": g.ModelHandle(descriptor=with_hook(model.descriptor, hook_id, **params), key=model.key, arch=model.arch)}


def _layers(text: str) -> str:
    try:
        layer_test(text, None)
    except ValueError as exc:
        raise g.UserError(str(exc)) from exc
    return str(text).strip() or "auto"


def _unet(model: g.ModelHandle, what: str) -> None:
    family = find_family(model.arch)
    if family is not None and family.sampling(model.arch).kind != "discrete":
        raise g.UserError(f"{what} works on UNet models (SD 1.5, SDXL); {model.arch} is a {family.title} model")


@g.node(
    id="AdaptiveProjectedGuidance", version="1.0", title="APG (adaptive projected guidance)", category=CATEGORY,
    keywords=["APG", "adaptive projected guidance", "oversaturation", "high cfg"],
    description="Replace the CFG difference by its part orthogonal to the conditional prediction (plus eta times the "
                "parallel part), with momentum and a norm cap: high CFG without the over-saturation. Needs a negative "
                "prompt and CFG above 1.",
    inputs=[In("model", "Model<A>"),
            In("eta", "Float", default=1.0, min=0.0, max=1.0, step=0.01, description="Weight of the parallel part (0 drops it)."),
            In("norm_threshold", "Float", default=5.0, min=0.0, max=50.0, step=0.1,
               description="Cap on the norm of the guidance difference (0: no cap)."),
            In("momentum", "Float", default=-0.5, min=-1.5, max=0.5, step=0.01,
               description="Running-average weight of the previous steps' difference (negative pushes away from them).")],
    comfy=g.comfy("APG", inputs={}, outputs=["model"], widgets=["eta", "norm_threshold", "momentum"]),
    **_MODEL,
)
def apg(ctx: g.Context, *, model, eta, norm_threshold, momentum) -> dict:
    return _hooked(model, "guider.apg", eta=float(eta), norm_threshold=float(norm_threshold), momentum=float(momentum))


@g.node(
    id="CFGZeroStar", version="1.0", title="CFG-Zero*", category=CATEGORY,
    keywords=["CFGZeroStar", "CFG-Zero*", "cfg zero star", "optimized scale"],
    description="Scale the unconditional prediction by its least-squares fit to the conditional one before CFG, and "
                "give the first steps a zero prediction (flow models). Needs a negative prompt and CFG above 1.",
    inputs=[In("model", "Model<A>"),
            In("zero_init_steps", "Int", default=1, min=0, max=20, description="Steps at the start with a zero prediction.")],
    comfy=g.comfy("CFGZeroStar", inputs={}, outputs=["model"], widgets=[]),
    **_MODEL,
)
def cfg_zero_star(ctx: g.Context, *, model, zero_init_steps) -> dict:
    return _hooked(model, "guider.cfg_zero_star", zero_init_steps=int(zero_init_steps))


@g.node(
    id="TangentialDampingCFG", version="1.0", title="TCFG (tangential damping CFG)", category=CATEGORY,
    keywords=["TCFG", "tangential damping", "TangentialDampingCFG"],
    description="Keep only the unconditional prediction's component along the main direction shared with the "
                "conditional one before CFG. Needs a negative prompt and CFG above 1.",
    inputs=[In("model", "Model<A>")],
    comfy=g.comfy("TCFG", inputs={}, outputs=["model"], widgets=[]),
    **_MODEL,
)
def tcfg(ctx: g.Context, *, model) -> dict:
    return _hooked(model, "guider.tcfg")


@g.node(
    id="MahiroGuidance", version="1.0", title="Mahiro guidance", category=CATEGORY,
    keywords=["Mahiro", "mahiro cfg"],
    description="Pull the CFG result toward the scaled conditional prediction by how much the scaled unconditional "
                "prediction agrees with it. Needs a negative prompt and CFG above 1.",
    inputs=[In("model", "Model<A>")],
    comfy=g.comfy("Mahiro", inputs={}, outputs=["model"], widgets=[]),
    **_MODEL,
)
def mahiro(ctx: g.Context, *, model) -> dict:
    return _hooked(model, "guider.mahiro")


@g.node(
    id="FreSca", version="1.0", title="FreSca (frequency-scaled guidance)", category=CATEGORY,
    keywords=["FreSca", "frequency guidance", "fourier"],
    description="Scale the CFG difference separately in low and high spatial frequencies. Needs a negative prompt and "
                "CFG above 1.",
    inputs=[In("model", "Model<A>"),
            In("scale_low", "Float", default=1.0, min=-10.0, max=10.0, step=0.01),
            In("scale_high", "Float", default=1.25, min=-10.0, max=10.0, step=0.01),
            In("freq_cutoff", "Int", default=20, min=1, max=10000,
               description="Half-width of the low-frequency square, in frequency cells of the latent.")],
    comfy=g.comfy("FreSca", inputs={}, outputs=["model"], widgets=["scale_low", "scale_high", "freq_cutoff"]),
    **_MODEL,
)
def fresca(ctx: g.Context, *, model, scale_low, scale_high, freq_cutoff) -> dict:
    return _hooked(model, "guider.fresca", scale_low=float(scale_low), scale_high=float(scale_high), freq_cutoff=int(freq_cutoff))


@g.node(
    id="PerturbedAttentionGuidance", version="1.0", title="PAG (perturbed-attention guidance)", category=CATEGORY,
    keywords=["PAG", "PerturbedAttentionGuidance", "perturbed attention"],
    description="One more conditional pass per step with the self-attention of some layers replaced by identity; the "
                "result is pushed away from it. Works with or without CFG.",
    inputs=[In("model", "Model<A>"),
            In("scale", "Float", default=3.0, min=0.0, max=100.0, step=0.1),
            In("layers", "String", default="auto", advanced=True,
               description="auto (a UNet's mid block, else the middle layer), mid, or a comma list of self-attention "
                           "layer indexes (negative: from the end).")],
    comfy=g.comfy("PerturbedAttentionGuidance", inputs={}, outputs=["model"], widgets=["scale"]),
    **_MODEL,
)
def pag(ctx: g.Context, *, model, scale, layers) -> dict:
    return _hooked(model, "guider.pag", scale=float(scale), layers=_layers(layers))


@g.node(
    id="SkipLayerGuidance", version="1.1", title="SLG (skip layer guidance)", category=CATEGORY,
    keywords=["SLG", "SkipLayerGuidanceDiT", "SkipLayerGuidanceSD3", "skip layer guidance"],
    description="Within a window of the schedule, one more conditional pass without some layers; the result is pushed "
                "away from it. Layers are skipped whole on networks that take a skip list, else their attention is "
                "skipped.",
    inputs=[In("model", "Model<A>"),
            In("layers", "String", default="7,8,9", description="Comma list of layer indexes (negative: from the end)."),
            In("scale", "Float", default=3.0, min=0.0, max=10.0, step=0.1),
            In("start_percent", "Float", default=0.01, min=0.0, max=1.0, step=0.001, description="Start of the window (fraction of the schedule).", was=["start"]),
            In("end_percent", "Float", default=0.15, min=0.0, max=1.0, step=0.001, description="End of the window.", was=["end"])],
    comfy=g.comfy("SkipLayerGuidanceSD3", outputs=["model"],
                  widgets=["layers", "scale", "start_percent", "end_percent"]),
    **_MODEL,
)
def slg(ctx: g.Context, *, model, layers, scale, start_percent, end_percent) -> dict:
    if float(end_percent) < float(start_percent):
        raise g.UserError("SLG: end_percent must not be before start_percent")
    methods.layer_list(layers)
    return _hooked(model, "guider.slg", layers=str(layers), scale=float(scale), start=float(start_percent), end=float(end_percent))


@g.node(
    id="SelfAttentionGuidance", version="1.0", title="SAG (self-attention guidance, SD 1.x and SDXL)", category=CATEGORY,
    keywords=["SAG", "SelfAttentionGuidance", "self attention guidance", "blur guidance"],
    description="UNet models: blur the regions the mid-block self-attention looks at, predict again there and push the "
                "result away from that blurred prediction.",
    inputs=[In("model", "Model<A>"),
            In("scale", "Float", default=0.5, min=-2.0, max=5.0, step=0.01),
            In("blur_sigma", "Float", default=2.0, min=0.1, max=10.0, step=0.1)],
    comfy=g.comfy("SelfAttentionGuidance", inputs={}, outputs=["model"], widgets=["scale", "blur_sigma"]),
    **_MODEL,
)
def sag(ctx: g.Context, *, model, scale, blur_sigma) -> dict:
    _unet(model, "SAG")
    return _hooked(model, "guider.sag", scale=float(scale), blur_sigma=float(blur_sigma))


@g.node(
    id="FreeU", version="1.0", title="FreeU (SD 1.x, SDXL)", category=CATEGORY,
    keywords=["FreeU", "FreeU_V2", "free lunch"],
    description="UNet models: scale the up-stage backbone features (b1, b2) and damp the low frequencies of their skip "
                "features (s1, s2). SDXL 1.3 / 1.4 / 0.9 / 0.2; SD 1.5 1.5 / 1.6 / 0.9 / 0.2.",
    inputs=[In("model", "Model<A>"),
            In("b1", "Float", default=1.3, min=0.0, max=10.0, step=0.01),
            In("b2", "Float", default=1.4, min=0.0, max=10.0, step=0.01),
            In("s1", "Float", default=0.9, min=0.0, max=10.0, step=0.01),
            In("s2", "Float", default=0.2, min=0.0, max=10.0, step=0.01)],
    comfy=g.comfy("FreeU", inputs={}, outputs=["model"], widgets=["b1", "b2", "s1", "s2"]),
    **_MODEL,
)
def freeu(ctx: g.Context, *, model, b1, b2, s1, s2) -> dict:
    _unet(model, "FreeU")
    return _hooked(model, "guider.freeu", b1=float(b1), b2=float(b2), s1=float(s1), s2=float(s2))


def _first(cond: g.ConditioningValue, what: str):
    if not cond.entries:
        raise g.UserError(f"{what}: the conditioning has no entries")
    return cond.entries[0]


@g.node(
    id="NormalizedAttentionGuidance", version="1.0", title="NAG (normalized attention guidance)", category=CATEGORY,
    keywords=["NAG", "normalized attention guidance", "negative prompt distilled", "NAGuidance"],
    description="A negative prompt that works at CFG 1 (distilled and turbo models): inside every attention layer the "
                "result is pushed away from the negative prompt's, with its size capped. Wire the result as the "
                "Sampler's positive.",
    type_params={"A": g.arch()},
    inputs=[In("positive", "Conditioning<A>"),
            In("negative", "Conditioning<A>", description="The prompt to steer away from (its first entry)."),
            In("scale", "Float", default=5.0, min=1.0, max=20.0, step=0.1, description="Extrapolation scale (1: off)."),
            In("tau", "Float", default=2.5, min=1.0, max=10.0, step=0.1, description="Cap on the norm ratio to the positive."),
            In("alpha", "Float", default=0.25, min=0.0, max=1.0, step=0.01, description="Blend of the guided result.")],
    outputs=[Out("positive", "Conditioning<A>")],
    device="cpu",
)
def nag(ctx: g.Context, *, positive, negative, scale, tau, alpha) -> dict:
    neg = _first(negative, "NAG negative")
    spec = {"context": neg.cross_attn, "attention_mask": (neg.extras or {}).get("attention_mask"), "scale": float(scale),
            "tau": float(tau), "alpha": float(alpha)}
    entries = [g.CondEntry(cross_attn=e.cross_attn, pooled=e.pooled, extras={**(e.extras or {}), methods.NAG_KEY: spec})
               for e in positive.entries]
    return {"positive": g.ConditioningValue(arch=positive.arch, entries=entries)}


@g.node(
    id="PerpNegGuidance", version="1.0", title="Perp-Neg", category=CATEGORY,
    keywords=["Perp-Neg", "PerpNeg", "PerpNegGuider", "perpendicular negative"],
    description="Use only the part of the negative prompt that does not overlap the positive one (relative to the "
                "empty prompt). Wire the result as the Sampler's positive, keep the negative; needs CFG above 1.",
    type_params={"A": g.arch()},
    inputs=[In("positive", "Conditioning<A>"),
            In("empty", "Conditioning<A>", description="The empty prompt, encoded with the same encoder."),
            In("neg_scale", "Float", default=1.0, min=0.0, max=100.0, step=0.01)],
    outputs=[Out("positive", "Conditioning<A>")],
    device="cpu",
)
def perp_neg(ctx: g.Context, *, positive, empty, neg_scale) -> dict:
    e0 = _first(empty, "Perp-Neg empty")
    spec = {"cross_attn": e0.cross_attn, "pooled": e0.pooled, "extras": dict(e0.extras or {}), "neg_scale": float(neg_scale)}
    entries = [g.CondEntry(cross_attn=e.cross_attn, pooled=e.pooled, extras={**(e.extras or {}), methods.PERP_NEG_KEY: spec})
               for e in positive.entries]
    return {"positive": g.ConditioningValue(arch=positive.arch, entries=entries)}


PREDICTIONS = ["auto", "eps", "v", "v_ztsnr", "flow"]
SHIFT_MODES = ["auto", "none", "fixed", "dynamic", "sigma_shift"]


@g.node(
    id="ModelSamplingOverride", version="1.1", title="Model sampling override", category="sampling/schedulers",
    keywords=["ModelSamplingDiscrete", "ModelSamplingSD3", "ModelSamplingAuraFlow", "ModelSamplingFlux", "v prediction",
              "zsnr", "ztsnr", "shift"],
    description="Override how a model is sampled: its prediction (eps, v, v with zero terminal SNR, flow) and, for flow "
                "models, the time shift (none, fixed mu, dynamic by image size, or the SD3 / Wan sigma shift). auto keeps "
                "the model's own. Changes the descriptor only.",
    type_params={"A": g.arch()},
    inputs=[In("model", "Model<A>"),
            In("prediction", "String", default="auto", choices=PREDICTIONS),
            In("shift_mode", "String", default="auto", choices=SHIFT_MODES, choices_were={"shift": "sigma_shift"}),
            In("shift", "Float", default=3.0, min=-4.0, max=100.0, step=0.01,
               description="mu when the mode is fixed; the sigma shift s when it is sigma_shift."),
            In("base_shift", "Float", default=BASE_SHIFT, min=-4.0, max=8.0, step=0.01, advanced=True),
            In("max_shift", "Float", default=MAX_SHIFT, min=-4.0, max=8.0, step=0.01, advanced=True)],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    models=["model"],
)
def model_sampling_override(ctx: g.Context, *, model, prediction, shift_mode, shift, base_shift, max_shift) -> dict:
    if prediction not in PREDICTIONS:
        raise g.UserError(f"prediction must be one of {PREDICTIONS}, got {prediction!r}")
    if shift_mode not in SHIFT_MODES:
        raise g.UserError(f"shift_mode must be one of {SHIFT_MODES}, got {shift_mode!r}")
    family = find_family(model.arch)
    own = family.sampling(model.arch) if family is not None else None
    block = dict(model.descriptor.get("sampling") or {})
    kind = block.get("kind") or (own.kind if own is not None else "discrete")
    if prediction in ("eps", "v", "v_ztsnr"):
        if kind == "flow":
            raise g.UserError(f"a {model.arch} model is a flow model: its prediction cannot be {prediction}")
        block.update(kind="discrete", prediction="eps" if prediction == "eps" else "v", ztsnr=prediction == "v_ztsnr")
    elif prediction == "flow":
        if kind != "flow":
            raise g.UserError(f"a {model.arch} model is not a flow model")
        block["kind"] = "flow"
    if shift_mode != "auto":
        if kind != "flow":
            raise g.UserError(f"a {model.arch} model is not a flow model: it has no time shift")
        if shift_mode == "none":
            shift_block = {"mode": "none"}
        elif shift_mode == "fixed":
            shift_block = {"mode": "fixed", "mu": float(shift)}
        elif shift_mode == "dynamic":
            base = dict(own.shift) if own is not None and own.shift.get("mode") == "dynamic" else {}
            shift_block = {**base, "mode": "dynamic", "base_shift": float(base_shift), "max_shift": float(max_shift)}
        else:
            if float(shift) <= 0.0:
                raise g.UserError("a sigma shift must be positive")
            shift_block = {"mode": "shift", "shift": float(shift)}
        block.update(kind="flow", shift=shift_block)
    descriptor = {**model.descriptor, "sampling": block}
    if (prediction, shift_mode) != ("auto", "auto"):
        descriptor = settings.note(descriptor, "model_sampling", "Model sampling override",
                                   {"prediction": prediction, "shift": block.get("shift") if shift_mode != "auto" else None})
    return {"model": g.ModelHandle(descriptor=descriptor, key=model.key, arch=model.arch)}
