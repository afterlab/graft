"""SD 1.x nodes: TextEncodeSD15. Loading is LoadCheckpoint (sdxl/nodes.py picks the family from the file)."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.conditioning.sdxl_text import WEIGHTINGS
from graft_core.families.sd15 import loaders  # noqa: F401  (registers the model loaders)
from graft_core.families.sd15.descriptors import DEFAULT_LAST_LAYER
from graft_core.families.sd15.text import encode_sd15
from graft_core.loras.engine import use_model
from graft_core.text.schedule import schedulable


@g.node(
    id="TextEncodeSD15",
    version="1.0",
    title="Text encode (SD 1.5)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "clip text encode", "prompt", "positive prompt", "negative prompt", "sd 1.5", "clip skip"],
    description="Encode a prompt with the SD 1.x text encoder (CLIP-L): (word:1.2) and [word] weights, BREAK, 75-token chunks. "
                "Clip skip comes from the text encoder input (Set CLIP last layer: -2 is clip skip 2). A negative prompt is a second encode.",
    inputs=[
        In("clip", "Clip<sd15>", label="Text encoder"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
        In("weighting", "String", default="comfy", choices=list(WEIGHTINGS), advanced=True,
           description="comfy: z = empty + (z - empty) * w; a1111: z * w, rescaled to the unweighted mean."),
    ],
    outputs=[Out("conditioning", "Conditioning<sd15>")],
    device="gpu",
    models=["clip"],
    chain=True,
    cache="disk",
)
@schedulable("text")
def text_encode_sd15(ctx: g.Context, *, clip: g.ModelHandle, text: str, weighting: str) -> dict:
    last = int(clip.descriptor.get("last_layer", DEFAULT_LAST_LAYER))
    with use_model(ctx, clip) as entry:
        enc = encode_sd15(entry.module.clip_l, text, last_layer=last, weighting=weighting, device=ctx.device)
    ctx.log.info("encoded %d chunk(s) of 75 tokens, layer %d, %s weighting", enc.chunks, last, weighting)
    return {"conditioning": g.ConditioningValue(arch="sd15", entries=[g.CondEntry(cross_attn=enc.context.float().cpu())])}
