"""ApplyControlNet (contract control-media.md section 4.2): one more control on every entry of the conditioning.

The node loads nothing: it reads the ControlNet file's header into a descriptor (family, layout, config, dtype)
and appends a control record plus the hint (and optional mask) to every entry of the positive and, when wired,
the negative conditioning (section 5.4). The sampler's `control` extension (`leaxer_control.sampling`) loads
the ControlNet with the UNet and applies it in every sampling path; chaining the node stacks controls.
`A` is bound by the ControlNet file's detected arch, so an SDXL ControlNet cannot be wired to FLUX conditioning.
"""

from __future__ import annotations

import leaxer as lx
import torch
from leaxer import In, Out

from leaxer_control import sampling
from leaxer_control.controls import UNION_TYPES, Control, control_type_index, with_control_all
from leaxer_control.hint import RESIZE_MODES
from leaxer_control.loaders.controlnet import CHOICES, controlnet_descriptor
from leaxer_core.image.tensors import mask_of, rgb_of

CONTROL_TYPES = ["auto", *UNION_TYPES]


def _conditioning(value: lx.ConditioningValue | None, side: str) -> lx.ConditioningValue | None:
    if value is not None and not value.entries:
        raise lx.UserError(f"the {side} conditioning has no entries")
    return value


@lx.node(
    id="ApplyControlNet",
    version="1.0",
    title="Apply ControlNet",
    category="control",
    description="Guide sampling with a ControlNet and a control map. Chain the node to stack controls; the same "
                "conditioning works in hires passes, tiled upscales and detailers (the map is cut to each tile or crop).",
    type_params={"A": lx.arch(from_model_file="control_net")},
    inputs=[
        In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>", optional=True,
           description="Receives the same control (the reference behaviour); leave unwired for FLUX without CFG."),
        In("control_net", "ModelFile<controlnet>", widget=lx.w.model("controlnet")),
        In("image", "Image", description="The control map in frame space (from a preprocessor or a pre-made map)."),
        In("strength", "Float", default=1.0, min=0.0, max=2.0, step=0.01, widget=lx.w.slider()),
        In("start_percent", "Float", default=0.0, min=0.0, max=1.0, step=0.01,
           description="The control starts at this share of the schedule (in model time)."),
        In("end_percent", "Float", default=1.0, min=0.0, max=1.0, step=0.01),
        In("control_type", "String", default="auto", choices=CONTROL_TYPES,
           description="Union ControlNets only: what the map is (auto is an error for them); ignored by single-type models."),
        In("vae", "Vae<A>", optional=True, description="Needed by FLUX ControlNets in the diffusers layout; unused for SDXL."),
        In("mask", "Mask", optional=True, advanced=True, description="Where the control applies (frame space)."),
        In("resize", "String", default="crop", choices=list(RESIZE_MODES), advanced=True,
           description="How the map meets a latent of another aspect: crop to cover, fit with black bars, or stretch."),
        In("dtype", "String", default="auto", choices=list(CHOICES), advanced=True,
           description="ControlNet weights: auto = fp16; fp8_e4m3fn stores linear weights in fp8 and casts them per call."),
    ],
    outputs=[Out("positive", "Conditioning<A>"), Out("negative", "Conditioning<A>")],
    device="cpu",
    models=["control_net"],
    comfy=lx.comfy("ControlNetApplyAdvanced", widgets=["strength", "start_percent", "end_percent"], outputs=["positive", "negative"]),
)
def apply_controlnet(ctx: lx.Context, *, positive, negative, control_net: lx.ModelFileRef, image, strength, start_percent,
                     end_percent, control_type, vae, mask, resize, dtype) -> dict:
    if not sampling.REGISTERED:
        raise lx.Unsupported("this leaxer.core sampler has no extension hook (leaxer_core.sampling.extensions): "
                             "a control would be ignored, so it is refused")
    positive, negative = _conditioning(positive, "positive"), _conditioning(negative, "negative")
    path = ctx.resolve_model(control_net)
    descriptor = controlnet_descriptor(path, sha256=control_net.sha256, dtype=dtype, name=control_net.name or path.name)
    if positive.arch != descriptor["arch"]:
        raise lx.UserError(f"an {descriptor['arch']} ControlNet cannot guide {positive.arch} conditioning")
    hint = rgb_of(image).detach().to("cpu", torch.float32)
    mask_t = None if mask is None else mask_of(mask).detach().to("cpu", torch.float32)
    control = Control(model=descriptor, family=descriptor["family"], hint=hint, strength=float(strength),
                      start_percent=float(start_percent), end_percent=float(end_percent),
                      control_type=control_type_index(control_type, descriptor["family"], ctx.log), resize=resize, mask=mask_t)
    ctx.log.info("ControlNet %s (%s, %s): strength %g, window %g-%g, hint %dx%d%s", descriptor["name"], descriptor["family"],
                 descriptor["dtype"], strength, start_percent, end_percent, hint.shape[2], hint.shape[1],
                 "" if control.control_type is None else f", type {control_type}")
    return {"positive": with_control_all(positive, control),
            "negative": None if negative is None else with_control_all(negative, control)}
