"""ApplyControlNet (contract control-media.md section 4.2): one more control on every entry of the conditioning.

The node loads nothing: it reads the ControlNet file's header into a descriptor (SDXL single-type or union, SD 1.x
ControlNet or T2I-Adapter, FLUX.1 XLabs or diffusers layout; family, config, dtype) and appends a control record plus the hint (and optional mask) to every entry of the positive and, when wired,
the negative conditioning (section 5.4). The sampler's `control` extension (`graft_control.sampling`) loads
the ControlNet with the network and applies it in every sampling path; chaining the node stacks controls. FLUX ControlNets in the
diffusers layout take their hint as a VAE latent, so they need the `vae` input (its descriptor rides on the control).
`A` is bound by the ControlNet file's detected arch, so an SDXL ControlNet cannot be wired to FLUX conditioning.
"""

from __future__ import annotations

import graft as g
import torch
from graft import In, Out

from graft_control import sampling
from graft_control.controls import UNION_TYPES, Control, control_type_index, with_control_all
from graft_control.hint import RESIZE_MODES
from graft_control.loaders import describe_controlnet
from graft_control.loaders.controlnet import CHOICES
from graft_control.loaders.flux_controlnet import FAMILY_DIFFUSERS
from graft_core.toolkit.images import mask_of, rgb_of

CONTROL_TYPES = ["auto", *UNION_TYPES]


def _conditioning(value: g.ConditioningValue | None, side: str) -> g.ConditioningValue | None:
    if value is not None and not value.entries:
        raise g.UserError(f"the {side} conditioning has no entries")
    return value


@g.node(
    id="ApplyControlNet",
    version="1.1",
    title="Apply ControlNet",
    category="conditioning/controlnet",
    keywords=["ControlNetApply", "ControlNetApplyAdvanced", "controlnet", "control net"],
    description="Guide sampling with a ControlNet (or an SD 1.x T2I-Adapter) and a control map. Chain the node to stack controls; the same "
                "conditioning works in hires passes, tiled upscales and detailers (the map is cut to each tile or crop).",
    type_params={"A": g.arch(from_model_file="control_net")},
    inputs=[
        In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>", optional=True,
           description="Receives the same control (the reference behaviour); leave unwired for FLUX without CFG."),
        In("control_net", "ModelFile<controlnet>", label="ControlNet", widget=g.w.model("controlnet")),
        In("image", "Image", description="The control map in frame space (from a preprocessor or a pre-made map)."),
        In("strength", "Float", default=1.0, min=0.0, max=2.0, step=0.01, widget=g.w.slider(), description="How strongly the control guides: a factor on its output (1 = as trained)."),
        In("start_percent", "Float", default=0.0, min=0.0, max=1.0, step=0.01,
           description="The control starts at this share of the schedule (in model time)."),
        In("end_percent", "Float", default=1.0, min=0.0, max=1.0, step=0.01),
        In("control_type", "String", default="auto", choices=CONTROL_TYPES,
           description="Union ControlNets with types or modes only: what the map is (auto is an error for them); ignored by "
                       "single-type models and by FLUX union models without a mode embedder."),
        In("vae", "Vae<A>", label="VAE", optional=True, description="Needed by FLUX ControlNets in the diffusers layout (the map is VAE-encoded "
                                                         "at the sampling size); unused otherwise."),
        In("mask", "Mask", optional=True, advanced=True, description="Where the control applies (frame space)."),
        In("resize", "String", default="crop", choices=list(RESIZE_MODES), advanced=True,
           description="How the map meets a latent of another aspect: crop to cover, fit with black bars, or stretch."),
        In("weight_dtype", "String", default="auto", choices=list(CHOICES), advanced=True,
           description="ControlNet weights: auto = fp16 (SDXL, SD 1.x, T2I-Adapter) or bf16 (FLUX); fp8_e4m3fn stores linear "
                       "weights in fp8 and casts them per call (fp16 for a T2I-Adapter).", was=["dtype"]),
        g.residency_input(),
    ],
    outputs=[Out("positive", "Conditioning<A>"), Out("negative", "Conditioning<A>")],
    device="cpu",
    models=["control_net"],
    comfy=g.comfy("ControlNetApplyAdvanced", widgets=["strength", "start_percent", "end_percent"], outputs=["positive", "negative"]),
)
def apply_controlnet(ctx: g.Context, *, positive, negative, control_net: g.ModelFileRef, image, strength, start_percent,
                     end_percent, control_type, vae, mask, resize, weight_dtype, residency: str = "auto") -> dict:
    if not sampling.REGISTERED:
        raise g.Unsupported("this graft.core sampler has no extension hook (graft_core.toolkit.sampling): "
                             "a control would be ignored, so it is refused")
    positive, negative = _conditioning(positive, "positive"), _conditioning(negative, "negative")
    path = ctx.resolve_model(control_net)
    descriptor = describe_controlnet(path, sha256=control_net.sha256, dtype=weight_dtype, name=control_net.name or path.name)
    descriptor = g.with_residency(descriptor, residency)
    if positive.arch != descriptor["arch"]:
        raise g.UserError(f"an {descriptor['arch']} ControlNet cannot guide {positive.arch} conditioning")
    vae_desc = None
    if descriptor["family"] == FAMILY_DIFFUSERS:
        if vae is None:
            raise g.UserError("vae: this FLUX ControlNet (diffusers layout) encodes its map with the VAE; wire the FLUX VAE to vae")
        vae_desc = vae.descriptor
    elif vae is not None:
        ctx.log.info("vae is not used by a %s ControlNet", descriptor["family"])
    hint = rgb_of(image).detach().to("cpu", torch.float32)
    mask_t = None if mask is None else mask_of(mask).detach().to("cpu", torch.float32)
    control = Control(model=descriptor, family=descriptor["family"], hint=hint, strength=float(strength),
                      start_percent=float(start_percent), end_percent=float(end_percent),
                      control_type=control_type_index(control_type, descriptor["family"], ctx.log, int(descriptor.get("modes") or 0)),
                      resize=resize, mask=mask_t, vae=vae_desc)
    ctx.log.info("ControlNet %s (%s, %s): strength %g, window %g-%g, hint %dx%d%s", descriptor["name"], descriptor["family"],
                 descriptor["dtype"], strength, start_percent, end_percent, hint.shape[2], hint.shape[1],
                 "" if control.control_type is None else f", type {control_type}")
    return {"positive": with_control_all(positive, control),
            "negative": None if negative is None else with_control_all(negative, control)}
