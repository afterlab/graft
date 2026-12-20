"""FLUX.1 Redux nodes: LoadStyleModel, LoadClipVision, ClipVisionEncode and ApplyStyleModel.

The reference flow (black-forest-labs/flux, diffusers `FluxPriorReduxPipeline`): a picture goes through the SigLIP
so400m-patch14-384 tower (`last_hidden_state`, 729 tokens of 1152), the Redux projection turns those into 729 tokens of
4096, and they are appended to the T5 tokens of FLUX.1's text conditioning (dev, schnell, Krea, Kontext). Strength:
`multiply` scales the style tokens (the diffusers `prompt_embeds_scale`); `attn_bias` leaves them as they are and adds
log(strength) to the attention logits of every query towards them (the `style_bias` sampler extension in this package).
Several pictures in a batch append one 729-token block each.
"""

from __future__ import annotations

import math
from typing import Any

import graft as g
import torch
from graft import In, Out

from graft_control.loaders import siglip
from graft_control.redux import extension
from graft_control.redux import model as redux
from graft_core.toolkit.images import compute_device, rgb_of, to_pil

STYLE_KIND = "graft.control.style_model"
VISION_KIND = "graft.control.clip_vision"
OUTPUT_KIND = "graft.control.clip_vision_output"
STRENGTH_TYPES = ["multiply", "attn_bias"]
CROPS = ["center", "none"]
MIN_BIAS_STRENGTH = 0.001  # log(0) is minus infinity: a zero strength is this (the reference clamps the same way)


class _Descriptor:
    """A model reference: the descriptor only; the tower is built and kept by the model manager on first use."""

    def __init__(self, descriptor: dict[str, Any]):
        self.descriptor = descriptor

    def to_bundle(self) -> tuple[dict[str, Any], dict[str, Any]]:
        return {}, {"descriptor": self.descriptor}

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]):
        return cls(dict(meta["descriptor"]))


@g.opaque(STYLE_KIND)
class StyleModel(_Descriptor):
    """A FLUX.1 style model (Redux)."""


@g.opaque(VISION_KIND)
class ClipVision(_Descriptor):
    """A CLIP or SigLIP vision encoder."""


@g.opaque(OUTPUT_KIND)
class ClipVisionOutput:
    """What an image encoder produced for a batch of pictures: `last_hidden_state` [N, T, D] and, when the tower has them,
    `image_embeds` and `pooled`."""

    def __init__(self, tensors: dict[str, torch.Tensor], kind: str, tokens: int):
        if "last_hidden_state" not in tensors:
            raise ValueError("a vision output needs last_hidden_state")
        self.tensors, self.kind, self.tokens = dict(tensors), kind, int(tokens)

    @property
    def last_hidden_state(self) -> torch.Tensor:
        return self.tensors["last_hidden_state"]

    def to_bundle(self) -> tuple[dict[str, Any], dict[str, Any]]:
        return dict(self.tensors), {"kind": self.kind, "tokens": self.tokens}

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> "ClipVisionOutput":
        return cls(dict(tensors), str(meta.get("kind", "")), int(meta.get("tokens", 0)))


@g.node(
    id="LoadStyleModel",
    version="1.1",
    title="Load style model (FLUX.1 Redux)",
    category="loaders/style-model",
    keywords=["StyleModelLoader", "redux", "flux redux", "style model loader"],
    description="Read a FLUX.1 Redux style model (flux1-redux-dev). It turns the tokens of a picture into extra text tokens "
                "for FLUX.1 dev, schnell, Krea dev and Kontext dev; see Apply style model.",
    inputs=[In("file", "ModelFile<style_model>", widget=g.w.model("style_model")), g.residency_input()],
    outputs=[Out("style_model", f"Opaque<{STYLE_KIND}>")],
    device="cpu",
    models=["file"],
    comfy=g.comfy("StyleModelLoader", inputs={"style_model_name": "file"}, outputs=["style_model"], widgets=["file"]),
)
def load_style_model(ctx: g.Context, *, file: g.ModelFileRef, residency: str = "auto") -> dict:
    path = ctx.resolve_model(file)
    descriptor = redux.redux_descriptor(path, sha256=file.sha256, name=file.name or path.name)
    ctx.log.info("style model %s: Redux, %d -> %d wide tokens", descriptor["name"], descriptor["in_dim"], descriptor["out_dim"])
    return {"style_model": StyleModel(g.with_residency(descriptor, residency))}


@g.node(
    id="LoadClipVision",
    version="1.1",
    title="Load CLIP vision",
    category="loaders/clip-vision",
    keywords=["CLIPVisionLoader", "siglip", "clip vision loader", "vision encoder"],
    description="Read an image encoder: SigLIP so400m-patch14-384 (FLUX.1 Redux), or a CLIP / SigLIP2 vision tower in the "
                "Hugging Face layout.",
    inputs=[
        In("file", "ModelFile<clip_vision>", widget=g.w.model("clip_vision")),
        In("dtype", "String", default="auto", choices=["auto", *siglip.DTYPES], advanced=True, description="Compute dtype of the tower (auto: fp16)."),
        g.residency_input(),
    ],
    outputs=[Out("clip_vision", f"Opaque<{VISION_KIND}>")],
    device="cpu",
    models=["file"],
    comfy=g.comfy("CLIPVisionLoader", inputs={"clip_name": "file"}, outputs=["clip_vision"], widgets=["file"]),
)
def load_clip_vision(ctx: g.Context, *, file: g.ModelFileRef, dtype: str, residency: str = "auto") -> dict:
    dtype = "fp16" if dtype == "auto" else dtype
    path = ctx.resolve_model(file)
    descriptor = siglip.image_encoder_descriptor(path, sha256=file.sha256, dtype=dtype, name=file.name or path.name)
    ctx.log.info("image encoder %s: %s, %d tokens of %d, patch %d, %s", descriptor["name"], descriptor["subtype"], descriptor["tokens"],
                 descriptor["hidden"], descriptor["patch"], dtype)
    return {"clip_vision": ClipVision(g.with_residency(descriptor, residency))}


def _pictures(images: Any, crop: str) -> list[Any]:
    frames = rgb_of(images).detach().to("cpu", torch.float32)
    pictures = []
    for frame in frames:
        pic = to_pil(frame).convert("RGB")
        if crop == "center":
            w, h = pic.size
            side = min(w, h)
            left, top = (w - side) // 2, (h - side) // 2
            pic = pic.crop((left, top, left + side, top + side))
        pictures.append(pic)
    return pictures


@g.node(
    id="ClipVisionEncode",
    version="1.0",
    title="CLIP vision encode",
    category="conditioning/style",
    keywords=["CLIPVisionEncode", "siglip encode", "image tokens"],
    description="Run pictures through an image encoder. crop center takes the largest centred square first; none gives the "
                "whole picture to the encoder's own resize (a non-square picture is stretched to the square input).",
    inputs=[
        In("clip_vision", f"Opaque<{VISION_KIND}>", label="CLIP vision"),
        In("image", "Image", description="One or more pictures (a batch)."),
        In("crop", "String", default="center", choices=CROPS),
    ],
    outputs=[Out("clip_vision_output", f"Opaque<{OUTPUT_KIND}>", label="CLIP vision output")],
    device="gpu", models=["clip_vision"],
    comfy=g.comfy("CLIPVisionEncode", inputs={"clip_vision": "clip_vision", "image": "image"}, outputs=["clip_vision_output"], widgets=["crop"]),
)
def clip_vision_encode(ctx: g.Context, *, clip_vision: ClipVision, image, crop: str) -> dict:
    if crop not in CROPS:
        raise g.UserError(f"crop must be one of {CROPS}, got {crop!r}")
    descriptor = clip_vision.descriptor
    device = compute_device(ctx)
    entry = ctx.models.materialize(g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch=descriptor["arch"]))
    pictures = _pictures(image, crop)
    with ctx.models.use(entry, device=device), torch.inference_mode():
        out = siglip.encode(entry, pictures)
    ctx.log.info("%s: %d picture(s), crop %s -> %s", descriptor["name"], len(pictures), crop, tuple(out["last_hidden_state"].shape))
    return {"clip_vision_output": ClipVisionOutput(out, descriptor["subtype"], descriptor["tokens"])}


def _bias_of(strength: float) -> float:
    return math.log(max(float(strength), MIN_BIAS_STRENGTH))


@g.node(
    id="ApplyStyleModel",
    version="1.0",
    title="Apply style model (FLUX.1 Redux)",
    category="conditioning/style",
    keywords=["StyleModelApply", "redux", "style reference", "image variation"],
    description="Add the style of a picture to a FLUX.1 conditioning: Redux turns the encoder's 729 SigLIP tokens into 729 "
                "text-width tokens appended to every entry's T5 tokens. multiply scales the tokens by strength; attn_bias adds "
                "log(strength) to how strongly the image tokens are attended to. Chain to add more pictures.",
    inputs=[
        In("conditioning", "Conditioning<flux1>"),
        In("style_model", f"Opaque<{STYLE_KIND}>", label="Style model"),
        In("clip_vision_output", f"Opaque<{OUTPUT_KIND}>", label="CLIP vision output"),
        In("strength", "Float", default=1.0, min=0.0, max=10.0, step=0.001, widget=g.w.slider(), description="How strongly the style guides: a factor (1 = as trained), applied as strength_type says."),
        In("strength_type", "String", default="multiply", choices=STRENGTH_TYPES,
           description="multiply scales the style tokens; attn_bias scales how much the image attends to them (the tokens keep their values)."),
    ],
    outputs=[Out("conditioning", "Conditioning<flux1>")],
    device="gpu", models=["style_model"],
    comfy=g.comfy("StyleModelApply", inputs={"conditioning": "conditioning", "style_model": "style_model", "clip_vision_output": "clip_vision_output"},
                  outputs=["conditioning"], widgets=["strength", "strength_type"]),
)
def apply_style_model(ctx: g.Context, *, conditioning: g.ConditioningValue, style_model: StyleModel, clip_vision_output: ClipVisionOutput,
                      strength: float, strength_type: str) -> dict:
    if strength_type not in STRENGTH_TYPES:
        raise g.UserError(f"strength_type must be one of {STRENGTH_TYPES}, got {strength_type!r}")
    if not conditioning.entries:
        raise g.UserError("the conditioning has no entries")
    if conditioning.arch != style_model.descriptor["arch"]:
        raise g.UserError(f"a {style_model.descriptor['arch']} style model cannot guide {conditioning.arch} conditioning")
    states = clip_vision_output.last_hidden_state
    if states.shape[-1] != style_model.descriptor["in_dim"]:
        raise g.UserError(f"{style_model.descriptor['name']} reads {style_model.descriptor['in_dim']} wide image tokens; the encoder gave "
                          f"{states.shape[-1]} ({clip_vision_output.kind}). Redux takes SigLIP so400m-patch14-384")
    device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    descriptor = dict(style_model.descriptor, dtype="bf16" if device.type == "cuda" else "fp32")
    descriptor["key"] = redux.manager_key(descriptor["file"]["sha256"], descriptor["dtype"], redux.LOADER)
    entry = ctx.models.materialize(g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch=descriptor["arch"]))
    with ctx.models.use(entry, device=device), torch.inference_mode():
        dtype = next(entry.module.parameters()).dtype
        tokens = entry.module(states.to(device, dtype)).float().cpu()  # [N, T, 4096]
    tokens = tokens.flatten(0, 1).unsqueeze(0)  # every picture's tokens one after the other
    if strength_type == "multiply":
        tokens = tokens * float(strength)
    count = int(tokens.shape[1])
    bias = strength_type == "attn_bias" and float(strength) != 1.0
    entries = []
    for e in conditioning.entries:
        start = int(e.cross_attn.shape[1])
        batch = max(e.cross_attn.shape[0], tokens.shape[0])
        joined = torch.cat([e.cross_attn.expand(batch, -1, -1), tokens.to(e.cross_attn.dtype).expand(batch, -1, -1)], dim=1)
        extras = dict(e.extras)
        if bias:
            extras[extension.KEY] = [*(extras.get(extension.KEY) or []), {"start": start, "count": count, "bias": _bias_of(strength)}]
        entries.append(g.CondEntry(cross_attn=joined, pooled=e.pooled, extras=extras))
    ctx.log.info("style model %s: %d picture(s) -> %d tokens appended, %s %g%s", style_model.descriptor["name"], states.shape[0], count,
                 strength_type, strength, f" (attention bias {_bias_of(strength):.3f})" if bias else "")
    return {"conditioning": g.ConditioningValue(arch=conditioning.arch, entries=entries)}
