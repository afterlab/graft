"""MiniMax H3-Image nodes: TextEncodeMiniMaxH3Image (the H3 encoder and recipe, families/h3/text.py)."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.families.h3.text import encode_prompt


@g.node(
    id="TextEncodeMiniMaxH3Image",
    version="1.0",
    title="Text encode (MiniMax H3-Image)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "prompt", "minimax", "h3-image", "qwen3-vl"],
    description="Encode a prompt for MiniMax H3-Image with its Qwen3-VL-32B encoder (the H3 one): the text as written, no chat "
                "template, read at layer 50. H3-Image is guidance-distilled: there is no negative prompt.",
    inputs=[
        In("clip", "Clip<h3_image>", label="CLIP"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
    ],
    outputs=[Out("conditioning", "Conditioning<h3_image>")],
    device="gpu",
    models=["clip"],
    chain=True,
    cache="disk",
)
def text_encode_minimax_h3_image(ctx: g.Context, *, clip: g.ModelHandle, text: str) -> dict:
    return {"conditioning": encode_prompt(ctx, clip, text, "h3_image")}
