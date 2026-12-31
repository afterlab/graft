"""Conditioning nodes: TextEncodeSDXL, ConditioningCombine, ConditioningConcat, ReferenceLatent (node-catalog.md section
2, 4.5)."""

from __future__ import annotations

from typing import Any

import graft as g
import torch
from graft import In, Out

from graft_core.conditioning import load, references  # noqa: F401  (load: registers Load conditioning)
from graft_core.conditioning.sdxl_text import WEIGHTINGS, encode_sdxl
from graft_core.family.registry import find_family
from graft_core.loras.engine import use_model
from graft_core.sampling import settings
from graft_core.sampling.models import size_ids
from graft_core.sdxl.descriptors import DEFAULT_LAST_LAYER
from graft_core.text import schedule
from graft_core.text.schedule import schedulable



@g.node(
    id="TextEncodeSDXL",
    version="1.0",
    title="Text encode (SDXL)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "CLIPTextEncodeSDXL", "clip text encode", "prompt", "positive prompt", "negative prompt"],
    description="Encode a prompt with both SDXL text encoders: (word:1.2) and [word] weights, BREAK, 75-token chunks, "
                "and the size / crop / target micro-conditioning. A negative prompt is a second encode.",
    inputs=[
        In("clip", "Clip<sdxl>", label="Text encoder"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
        In("width", "Int", default=1024, min=64, max=16384, step=8, advanced=True, description="Original image width the model is told about."),
        In("height", "Int", default=1024, min=64, max=16384, step=8, advanced=True),
        In("crop_w", "Int", default=0, min=0, max=16384, advanced=True, description="Crop offset from the left."),
        In("crop_h", "Int", default=0, min=0, max=16384, advanced=True, description="Crop offset from the top."),
        In("target_width", "Int", default=1024, min=64, max=16384, step=8, advanced=True),
        In("target_height", "Int", default=1024, min=64, max=16384, step=8, advanced=True),
        In("weighting", "String", default="comfy", choices=list(WEIGHTINGS), advanced=True,
           description="comfy: z = empty + (z - empty) * w; a1111: z * w, rescaled to the unweighted mean."),
    ],
    outputs=[Out("conditioning", "Conditioning<sdxl>")],
    device="gpu",
    models=["clip"],
    chain=True,
    cache="disk",
    comfy=g.comfy("CLIPTextEncode", inputs={}, outputs=["conditioning"], widgets=["text"]),
)
@schedulable("text")
def text_encode_sdxl(ctx: g.Context, *, clip: g.ModelHandle, text: str, width: int, height: int, crop_w: int, crop_h: int,
                     target_width: int, target_height: int, weighting: str) -> dict:
    last = int(clip.descriptor.get("last_layer", DEFAULT_LAST_LAYER))
    with use_model(ctx, clip) as entry:
        towers = entry.module
        enc = encode_sdxl(towers.clip_l, towers.clip_g, text, last_layer=last, weighting=weighting, device=ctx.device)
    ctx.log.info("encoded %d chunk(s) of 75 tokens, layer %d, %s weighting", enc.chunks, last, weighting)
    extras = {"time_ids": size_ids(height, width, crop_h, crop_w, (target_height, target_width))}
    entry = g.CondEntry(cross_attn=enc.context.float().cpu(), pooled=enc.pooled.float().cpu(), extras=extras)
    return {"conditioning": g.ConditioningValue(arch="sdxl", entries=[entry])}


@g.node(
    id="ConditioningCombine",
    version="1.0",
    title="Combine conditioning",
    category="conditioning/combine",
    keywords=["ConditioningCombine", "merge conditioning", "add prompts"],
    description="Several conditionings as one: every entry is evaluated at sampling and the predictions are averaged "
                "by their strengths.",
    type_params={"A": g.arch()},
    inputs=[In("items", "Conditioning<A>", variadic=(2, None))],
    outputs=[Out("conditioning", "Conditioning<A>")],
    device="cpu",
)
def conditioning_combine(ctx: g.Context, *, items: list[g.ConditioningValue]) -> dict:
    arch = items[0].arch
    if any(item.arch != arch for item in items):
        raise g.UserError(f"cannot combine conditionings of different archs: {sorted({i.arch for i in items})}")
    return {"conditioning": g.ConditioningValue(arch=arch, entries=[e for item in items for e in item.entries])}


def _grow_batch(t: torch.Tensor, b: int) -> torch.Tensor:
    return t.expand(b, *t.shape[1:]) if t.shape[0] == 1 and b > 1 else t


def _joined_rows(a: torch.Tensor | None, b: torch.Tensor | None, fill: Any, n_a: int, n_b: int) -> torch.Tensor | None:
    """One per-token extra of two joined prompts of `n_a` and `n_b` tokens (`FamilySpec.token_extras`); None when neither has it."""
    if fill is None or (a is None and b is None):
        a, b = (b, None) if a is None else (a, b)
        if b is None:
            return a
    like = a if a is not None else b
    dim = 0 if like.ndim == 1 else 1
    if a is None or b is None:
        shape = list(like.shape)
        shape[dim] = n_a if a is None else n_b
        made = torch.full(shape, fill, dtype=like.dtype, device=like.device)
        a, b = (made, b) if a is None else (a, made)
    if dim:
        rows = max(a.shape[0], b.shape[0])
        a, b = _grow_batch(a, rows), _grow_batch(b, rows)
    return torch.cat([a, b.to(a.device, a.dtype)], dim=dim)


@g.node(
    id="ConditioningConcat",
    version="1.0",
    title="Concat conditioning",
    category="conditioning/combine",
    keywords=["ConditioningConcat", "join conditioning"],
    description="Append the tokens of `from` (its first entry) to every entry of `to` along the token axis, with what the family "
                "keeps per token (the sound's text of LTX, masks); pooled output and everything else stay those of `to`.",
    type_params={"A": g.arch()},
    inputs=[In("to", "Conditioning<A>"), In("from", "Conditioning<A>")],
    outputs=[Out("conditioning", "Conditioning<A>")],
    device="cpu",
    comfy=g.comfy("ConditioningConcat", inputs={"conditioning_to": "to", "conditioning_from": "from"}, outputs=["conditioning"]),
)
def conditioning_concat(ctx: g.Context, **ports) -> dict:
    to, source = ports["to"], ports["from"]
    if to.arch != source.arch:
        raise g.UserError(f"cannot concat conditionings of different archs: {to.arch} and {source.arch}")
    tail, more = source.entries[0].cross_attn, source.entries[0].extras or {}
    if references.KEY in more:
        ctx.log.warning("the reference pictures of `from` are not taken over: add them to `to`")
    if any(schedule.KEY in x for x in (more, *(e.extras or {} for e in to.entries))):
        ctx.log.warning("a joined prompt does not switch during sampling: of a prompt schedule it keeps the first prompt")
    family = find_family(to.arch)
    fills = {"attention_mask": 1, **(family.token_extras if family is not None else {})}
    entries = []
    for e in to.entries:
        b = max(e.cross_attn.shape[0], tail.shape[0])
        joined = torch.cat([_grow_batch(e.cross_attn, b), _grow_batch(tail, b).to(e.cross_attn.dtype)], dim=1)
        extras = dict(e.extras or {})
        for name, fill in fills.items():
            row = _joined_rows(extras.get(name), more.get(name), fill, e.cross_attn.shape[1], tail.shape[1])
            if row is not None:
                extras[name] = row
        entries.append(g.CondEntry(cross_attn=joined, pooled=e.pooled, extras=extras))
    return {"conditioning": g.ConditioningValue(arch=to.arch, entries=entries)}


@g.node(
    id="ReferenceLatent",
    version="1.0",
    title="Reference latent",
    category="conditioning/guidance",
    keywords=["reference latent", "edit reference", "multi reference", "image reference", "layout box"],
    description="Add an encoded image (VAE Encode) as one more reference to every entry of a conditioning, for families "
                "that edit from references (several in a row make a multi-reference list, in order). Optional boxes "
                "(x0, y0, x1, y1 in 0..1) and a description place it in a layout for families that read one. "
                "FLUX.2, FLUX 3, Krea 2, Qwen-Image Edit, MOSS-Image and MiniMax H3-Image read them. "
                "FLUX.1 Kontext has its own node, FLUX.1 Kontext reference. The prompt calls them image 1, image 2 ... in this order "
                "(FLUX 3: the first image, the second image).",
    type_params={"A": g.arch()},
    inputs=[
        In("conditioning", "Conditioning<A>"),
        In("latent", "Latent<A>"),
        In("desc", "String", default="", advanced=True, description="What the reference shows (layout families)."),
        In("src_bbox", "String", default="", advanced=True, widget=g.w.bbox(single=True), description="The part of the reference meant: x0, y0, x1, y1 in 0..1."),
        In("tgt_bbox", "String", default="", advanced=True, widget=g.w.bbox(single=True), description="Where it goes in the output: x0, y0, x1, y1 in 0..1."),
    ],
    outputs=[Out("conditioning", "Conditioning<A>")],
    device="cpu",
)
def reference_latent(ctx: g.Context, *, conditioning: g.ConditioningValue, latent: g.LatentValue, desc: str = "", src_bbox: str = "",
                     tgt_bbox: str = "") -> dict:
    family = find_family(conditioning.arch)
    if family is not None and family.reference_nodes:
        raise g.UserError(f"{family.title} takes its reference pictures from {family.reference_nodes}, with their places in the prompt: add this one there")
    if family is None or family.references is None:
        ctx.log.warning("%s does not say that it reads references: this one may do nothing", family.title if family is not None else conditioning.arch)
    elif not family.references:
        settings.did_nothing(ctx, "Reference latent", f"{family.title} does not read reference pictures", "Take it out. FLUX.1 Kontext takes "
                             "pictures from FLUX.1 Kontext reference, MiniMax H3 and Qwen-Image 2.1 from their own text encode nodes; for the "
                             "others use the family's image-to-image or control nodes.")
        return {"conditioning": conditioning}
    if latent.samples.ndim not in (4, 5):
        raise g.UserError(f"a reference is an image or video latent, got {tuple(latent.samples.shape)}")
    out = references.add(conditioning, latent.samples.float(), desc=str(desc or ""), src_bbox=references.box(src_bbox),
                         tgt_bbox=references.box(tgt_bbox))
    ctx.log.info("reference %d added (%s)", len(references.of(out.entries[0])), "x".join(str(n) for n in latent.samples.shape))
    return {"conditioning": out}
