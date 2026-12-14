"""MiniMax H3 nodes: TextEncodeMiniMaxH3. The encoder loads through LoadTextEncoder (family h3)."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.families.h3.text import encode_prompt


@g.node(
    id="TextEncodeMiniMaxH3",
    version="1.0",
    title="Text encode (MiniMax H3)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "prompt", "minimax", "h3", "qwen3-vl", "video prompt"],
    description="Encode a prompt for MiniMax H3 (video with sound) with its Qwen3-VL-32B encoder: the text as written, no chat "
                "template, read at layer 50. H3 is guidance-distilled: there is no negative prompt. Describe the sound in the "
                "prompt too.",
    inputs=[
        In("clip", "Clip<h3>", label="CLIP"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
    ],
    outputs=[Out("conditioning", "Conditioning<h3>")],
    device="gpu",
    models=["clip"],
    chain=True,
    cache="disk",
)
def text_encode_minimax_h3(ctx: g.Context, *, clip: g.ModelHandle, text: str) -> dict:
    return {"conditioning": encode_prompt(ctx, clip, text, "h3")}
