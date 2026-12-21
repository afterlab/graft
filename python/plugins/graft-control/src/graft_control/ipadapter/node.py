"""ApplyIPAdapter (contract control-media.md section 4.3): image prompts on every entry of the conditioning.

The node encodes the reference images with the CLIP vision encoder (prepared per `crop`), projects them to image
tokens with the adapter's projection (SDXL base: ViT-H image embeds -> 4 tokens; plus / plus-face: penultimate hidden
states -> 16 tokens through the resampler; FLUX XLabs: ViT-L/14 image embeds -> 16 tokens of width 4096), builds the uncond tokens, combines several references, and appends one
adapter record to every entry: image tokens on the positive side, uncond tokens on the negative (section 5.4). The
sampler's `ip_adapter` extension loads the per-layer key/value projections with the UNet and applies them through
decoupled cross attention in every sampling path; chaining the node stacks adapters. `A` is bound by the adapter
file's arch, so an SDXL adapter cannot be wired to FLUX conditioning.
"""

from __future__ import annotations

from dataclasses import replace

import graft as g
import torch
from graft import In, Out

from graft_control.ipadapter import extension
from graft_control.ipadapter import reference as ref
from graft_control.ipadapter.records import IpAdapter, with_adapter_all
from graft_control.ipadapter.weights import FLUX_WEIGHT_TYPES, SD15_WEIGHT_TYPES, WEIGHT_TYPES
from graft_control.loaders.clip_vision import clip_vision_descriptor
from graft_control.loaders.ipadapter import FLUX_XLABS, SD15_FAMILIES, ipadapter_descriptors
from graft_core.toolkit.images import mask_of, rgb_of


def _conditioning(value: g.ConditioningValue | None, side: str) -> g.ConditioningValue | None:
    if value is not None and not value.entries:
        raise g.UserError(f"the {side} conditioning has no entries")
    return value


def _check_encoder(proj: dict, vision: dict) -> None:
    """The adapter's projection input must match what the encoder gives (image embeds or hidden states)."""
    cfg, plus = vision["config"], proj["kind"] == "plus"
    have = cfg["hidden_size"] if plus else cfg["projection_dim"]
    need = proj["config"]["embed_dim"]
    if have != need:
        what = "hidden size" if plus else "image embedding width"
        release = ("ViT-L/14 for the FLUX release" if proj["family"] == FLUX_XLABS
                   else "ViT-H for the SD 1.x and SDXL releases (ViT-bigG for the vit-G ones)")
        raise g.UserError(f"clip_vision: this {proj['family']} IP-Adapter needs a CLIP vision encoder with {what} {need} ({release}); "
                           f"{vision['name']} is {vision['subtype']} with {what} {have}")


@g.node(
    id="ApplyIPAdapter",
    version="1.0",
    title="Apply IP-Adapter",
    category="conditioning/ip-adapter",
    keywords=["IPAdapter", "IPAdapterAdvanced", "IPAdapterApply", "ip adapter", "reference image", "image prompt"],
    description="Prompt with reference images through an IP-Adapter: the positive side gets the image tokens, the negative the "
                "uncond tokens. Weight types steer where the reference acts (style_transfer, composition, ...). Chain to stack.",
    type_params={"A": g.arch(from_model_file="ipadapter")},
    inputs=[
        In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>", optional=True,
           description="Receives the uncond image tokens. A negative that bypasses this node runs without image attention "
                       "(a stronger effect)."),
        In("ipadapter", "ModelFile<ipadapter>", label="IP-Adapter", widget=g.w.model("ipadapter")),
        In("clip_vision", "ModelFile<clip_vision>", label="CLIP vision", widget=g.w.model("clip_vision"),
           description="The adapter's image encoder: ViT-H for the SD 1.x and SDXL adapters, ViT-L/14 for the FLUX adapter."),
        In("images", "Image", description="One or more reference images (a batch)."),
        In("image_weights", "String", default="", advanced=True,
           description="Comma-separated weight per reference image; empty = all 1."),
        In("combine", "String", default="concat", choices=list(ref.COMBINES),
           description="How several references merge: concat (all tokens), average, or norm_average (weights normalised)."),
        In("weight", "Float", default=1.0, min=-1.0, max=3.0, step=0.01, widget=g.w.slider(), description="How strongly the picture guides: a factor on its attention (1 = as trained, below 0 pushes away)."),
        In("weight_type", "String", default="linear", choices=list(WEIGHT_TYPES),
           description="Weight per block: linear everywhere, eased along the blocks, weak or strong parts, or the InstantStyle "
                       "style / composition blocks (SDXL). SD 1.x takes no InstantStyle types. FLUX takes linear and the eased "
                       "types along its 19 double blocks."),
        In("weight_composition", "Float", default=1.0, min=-1.0, max=3.0, step=0.01, advanced=True,
           description="The composition weight of style_and_composition."),
        In("start_percent", "Float", default=0.0, min=0.0, max=1.0, step=0.01,
           description="The adapter starts at this share of the schedule (in model time)."),
        In("end_percent", "Float", default=1.0, min=0.0, max=1.0, step=0.01),
        In("attn_mask", "Mask", optional=True, description="Where the reference applies (frame space)."),
        In("crop", "String", default="center", choices=list(ref.CROPS), advanced=True,
           description="How a reference meets the encoder's square input: center crop, pad, or stretch."),
        In("noise", "Float", default=0.0, min=0.0, max=1.0, step=0.01, advanced=True,
           description="Noise in the uncond image instead of zeros."),
        g.residency_input(),
    ],
    outputs=[Out("positive", "Conditioning<A>"), Out("negative", "Conditioning<A>")],
    device="gpu",
    models=["ipadapter", "clip_vision"],
)
def apply_ipadapter(ctx: g.Context, *, positive, negative, ipadapter: g.ModelFileRef, clip_vision: g.ModelFileRef, images,
                    image_weights, combine, weight, weight_type, weight_composition, start_percent, end_percent, attn_mask, crop,
                    noise, residency: str = "auto") -> dict:
    if not extension.REGISTERED:
        raise g.Unsupported("this graft.core sampler has no extension hook (graft_core.toolkit.sampling): "
                             "an IP-Adapter would be ignored, so it is refused")
    positive, negative = _conditioning(positive, "positive"), _conditioning(negative, "negative")
    if weight_type not in WEIGHT_TYPES:
        raise g.UserError(f"weight_type must be one of {list(WEIGHT_TYPES)}, got {weight_type!r}")
    device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    run_dtype = "fp16" if device.type == "cuda" else "fp32"
    ip_path = ctx.resolve_model(ipadapter)
    # the per-layer projections run in the network's compute dtype (the family default: fp16 SDXL UNet, bf16 FLUX)
    proj_d, layers_d = ipadapter_descriptors(ip_path, sha256=ipadapter.sha256, proj_dtype=run_dtype, name=ipadapter.name or ip_path.name)
    proj_d, layers_d = g.with_residency(proj_d, residency), g.with_residency(layers_d, residency)
    flux = layers_d["family"] == FLUX_XLABS
    if positive.arch != layers_d["arch"]:
        raise g.UserError(f"an {layers_d['arch']} IP-Adapter cannot guide {positive.arch} conditioning")
    if flux and weight_type not in FLUX_WEIGHT_TYPES:
        raise g.UserError(f"weight_type {weight_type!r} is an SDXL block selection; the FLUX adapter takes {list(FLUX_WEIGHT_TYPES)}")
    if layers_d["family"] in SD15_FAMILIES and weight_type not in SD15_WEIGHT_TYPES:
        raise g.UserError(f"weight_type {weight_type!r} selects SDXL's InstantStyle blocks; an SD 1.x adapter takes {list(SD15_WEIGHT_TYPES)}")
    cv_path = ctx.resolve_model(clip_vision)
    vision_d = g.with_residency(clip_vision_descriptor(cv_path, sha256=clip_vision.sha256, dtype=run_dtype, name=clip_vision.name or cv_path.name),
                                 residency)
    _check_encoder(proj_d, vision_d)
    frames = rgb_of(images).detach().to("cpu", torch.float32)
    weights = ref.parse_weights(image_weights, frames.shape[0])
    size, plus = int(vision_d["config"]["image_size"]), proj_d["kind"] == "plus"
    pixels = ref.prepare(frames, size, crop).to(device)
    models = ctx.models
    encoder = models.materialize(g.ModelHandle(descriptor=vision_d, key=vision_d["key"], arch=vision_d["arch"]))
    with models.use(encoder, device=device), torch.inference_mode():
        embeds = ref.encode(encoder.module, pixels, plus)
        if plus or noise > 0.0:
            uncond = ref.encode(encoder.module, ref.uncond_input(size, float(noise), device), plus)
        else:
            uncond = torch.zeros_like(embeds[:1])
    proj = models.materialize(g.ModelHandle(descriptor=proj_d, key=proj_d["key"], arch=proj_d["arch"]))
    with models.use(proj, device=device), torch.inference_mode():
        tokens, uncond_tokens = ref.project(proj.module, embeds).cpu(), ref.project(proj.module, uncond).cpu()
    pos_tokens, neg_tokens = ref.combine(tokens, uncond_tokens, weights, combine)
    mask = None
    if attn_mask is not None:
        mask = mask_of(attn_mask).detach().to("cpu", torch.float32)
        if mask.shape[0] > 1:
            ctx.log.info("attn_mask has a batch of %d; the first mask is used", mask.shape[0])
            mask = mask[:1]
    adapter = IpAdapter(model=layers_d, family=layers_d["family"], tokens=pos_tokens, weight=float(weight), weight_type=weight_type,
                        weight_composition=float(weight_composition), start_percent=float(start_percent),
                        end_percent=float(end_percent), mask=mask)
    ctx.log.info("IP-Adapter %s (%s, %s encoder %s at %d px, crop %s): %d reference(s) %s -> %d tokens, weight %g (%s%s), window %g-%g%s%s",
                 layers_d["name"], layers_d["family"], vision_d["subtype"], vision_d["dtype"], size, crop, frames.shape[0], combine,
                 pos_tokens.shape[1], weight, weight_type,
                 f", composition {weight_composition:g}" if weight_type == "style_and_composition" else "", start_percent, end_percent,
                 "" if mask is None else f", mask {mask.shape[2]}x{mask.shape[1]}", "" if noise <= 0.0 else f", uncond noise {noise:g}")
    if not plus and noise <= 0.0:
        ctx.log.debug("uncond tokens: projection of zero image embeddings")
    return {"positive": with_adapter_all(positive, adapter),
            "negative": None if negative is None else with_adapter_all(negative, replace(adapter, tokens=neg_tokens))}
