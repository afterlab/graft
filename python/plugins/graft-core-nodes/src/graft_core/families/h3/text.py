"""MiniMax H3 / H3-Image text conditioning: the recipe (SM8) and the encode helper both families' text nodes use.

The conditioner is Qwen3-VL-32B read to `hidden_states[50]`: the output of decoder layer 49, before any final norm
(the published encoder export stops there and has no norm; a full 64-layer Qwen3-VL-32B file is built to 50 layers).
The prompt goes in verbatim: no chat template, no special tokens (diffusers MiniMaxH3TextEncoderStep /
MiniMaxH3Image's text step, `tokenizer(prompt, add_special_tokens=False)` then `get_qwen3vl_prompt_embeds`). One request
is one sequence, so there is no padding and no negative prompt (the checkpoints are guidance-distilled).

Tokenizer: the release's tokenizer is the Qwen3-VL one (the same vocab.json, merges and 26 added tokens as the vendored
`qwen3_vl` tokenizer, so prompt ids are identical), except that its config adds 7 special tokens (`RELEASE_ONLY_TOKENS`,
ids 151669 and up). A prompt that contains one of those literal tags is split into ordinary tokens here; the encode
node warns when that happens.

Memory plan: LoadTextEncoder's `residency = unload_after_use` drops the 15.7 GB encoder once the run's encodes are done,
before the DiT loads; the encode node's output is disk-cached, so the encoder only loads again when a prompt changes.
Image and video inputs (vision blocks) come with HX3/HX5.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_core.families.h3.family import TEXT_SLOT
from graft_core.text.recipe import template
from graft_core.text.registry import register_recipe
from graft_core.text.spec import Recipe, TapSpec

LAYER = 50  # hidden_states index the DiT reads
SUBTYPE = "qwen3vl_32b_h3"  # the published 50-layer export (LoadTextEncoder also takes a full Qwen3-VL-32B file)
TEXT_TAG = 1  # modality of text rows in the packed sequence (0 video, 1 text, 2 audio)
# Special tokens the release's tokenizer config adds on top of Qwen3-VL's (the vendored tokenizer has no ids for them).
RELEASE_ONLY_TOKENS = ("<d>", "</d>", "<|cutoff|>", "<|lyrics_start|>", "<|lyrics_end|>", "<|caption_start|>", "<|caption_end|>")

RECIPE = register_recipe(Recipe(id="minimax_h3", version=1, render=template("{}"), taps=TapSpec(layers=(LAYER,), prenorm_last=True),
                                padding="none", post="masked_list"))
SLOT = TEXT_SLOT
assert SLOT.subtype == SUBTYPE and SLOT.options["recipe"] == RECIPE.id


def encode_prompt(ctx: g.Context, clip: g.ModelHandle, text: str, arch: str) -> g.ConditioningValue:
    """One prompt through the H3 recipe -> Conditioning<arch> with one entry: cross_attn [1, L, 5120] bf16 on the CPU."""
    from graft_core.text.api import encode_with

    if clip.descriptor.get("arch") not in (None, arch):
        raise g.UserError(f"this text encoder was loaded for {clip.descriptor.get('arch')}, not {arch}")
    tags = [t for t in RELEASE_ONLY_TOKENS if t in text]
    if tags:
        ctx.log.warning("the prompt contains %s, which MiniMax's own tokenizer reads as special tokens; here it is read as plain text",
                        ", ".join(tags))
    out = encode_with(ctx, clip, RECIPE, [text])
    emb: torch.Tensor = out.embeds[0]
    if emb.shape[0] == 0:
        raise g.UserError("the prompt is empty: MiniMax H3 needs at least one token of text")
    ctx.log.info("MiniMax H3 text: %d tokens, hidden_states[%d] (%s), |x| mean %.3f", emb.shape[0], LAYER, emb.dtype,
                 float(emb.float().norm(dim=-1).mean()))
    extras: dict[str, Any] = {"tokens": int(emb.shape[0]), "text_tag": TEXT_TAG}
    entry = g.CondEntry(cross_attn=emb[None].to(torch.bfloat16).cpu(), extras=extras)
    return g.ConditioningValue(arch=arch, entries=[entry])
