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
FL2VA keyframes (`encode_keyframes`, diffusers MiniMaxH3FL2VATextEncoderStep): per keyframe i (from 1) the tokens of
"<Picture i>: " (tagged text), then a vision block `<|vision_start|>` + one `<|image_pad|>` per merged patch +
`<|vision_end|>` (tagged video, 0), then the prompt (text); the keyframes (at the canvas size) through Qwen3-VL's vision
tower at its processor's default sizing. Ref2VA (`encode_references`, diffusers MiniMaxH3Ref2VATextEncoderStep): per
reference its label (`<Picture i>`, `<Audio j>`, `<Video k>`) and vision blocks, then the prompt (`ref2va.presentation`).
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


VISION_FAMILY = "qwen3_vl"  # the conditioner's vision processor and tokenizer
VISION_START, IMAGE_PAD, VISION_END = "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"
VIDEO_TAG = 0  # a keyframe's vision block rows are tagged video


def keyframe_presentation(tok: Any, prompt: str, pads: list[int]) -> tuple[list[int], list[int]]:
    """Token ids and modality tags of the FL2VA presentation for keyframes with `pads` image-pad tokens each."""
    ids: list[int] = []
    tags: list[int] = []
    start, pad, end = (tok.convert_tokens_to_ids(t) for t in (VISION_START, IMAGE_PAD, VISION_END))
    for i, n in enumerate(pads):
        label = tok(f"<Picture {i + 1}>: ", add_special_tokens=False)["input_ids"]
        block = [start] + [pad] * n + [end]
        ids += label + block
        tags += [TEXT_TAG] * len(label) + [VIDEO_TAG] * len(block)
    words = tok(prompt, add_special_tokens=False)["input_ids"]
    ids += words
    tags += [TEXT_TAG] * len(words)
    return ids, tags


def encode_keyframes(ctx: g.Context, clip: g.ModelHandle, text: str, pictures: list[Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """[L, 5120] states (bf16, CPU) and [L] modality tags of the FL2VA presentation of `pictures` (PIL, canvas size)."""
    from graft_core.loading.memory import encoder_device
    from graft_core.loras.engine import use_model
    from graft_core.text import api
    from graft_core.text.vision.processing import processor

    if clip.descriptor.get("arch") not in (None, "h3"):
        raise g.UserError(f"this text encoder was loaded for {clip.descriptor.get('arch')}, not h3")
    found = [t for t in RELEASE_ONLY_TOKENS if t in text]
    if found:
        ctx.log.warning("the prompt contains %s, which MiniMax's own tokenizer reads as special tokens; here it is read as plain text",
                        ", ".join(found))
    vision = api.vision_inputs(VISION_FAMILY, images=pictures)
    pads = [api.tokens_per_image(VISION_FAMILY, grid) for grid in vision["image_grid_thw"]]
    ids, tags = keyframe_presentation(processor(VISION_FAMILY).tokenizer, text, pads)
    slot = clip.descriptor.get("slot", "text")
    with use_model(ctx, clip, device=encoder_device(ctx, clip.descriptor)) as entry:
        out = api.encode_ids(getattr(entry.module, slot), ids, TapSpec(layers=(LAYER,), prenorm_last=True), vision=vision)
    emb = out.embeds
    if emb.ndim == 3:
        emb = emb[0]
    return emb.to(torch.bfloat16).cpu(), torch.tensor(tags, dtype=torch.long)


def encode_references(ctx: g.Context, clip: g.ModelHandle, text: str, refs: list[Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """[L, 5120] states (bf16, CPU) and [L] modality tags of the Ref2VA presentation of normalised references
    (`ref2va.normalize`)."""
    from graft_core.families.h3 import ref2va
    from graft_core.loading.memory import encoder_device
    from graft_core.loras.engine import use_model
    from graft_core.text import api
    from graft_core.text.vision.processing import processor

    if clip.descriptor.get("arch") not in (None, "h3"):
        raise g.UserError(f"this text encoder was loaded for {clip.descriptor.get('arch')}, not h3")
    found = [t for t in RELEASE_ONLY_TOKENS if t in text]
    if found:
        ctx.log.warning("the prompt contains %s, which MiniMax's own tokenizer reads as special tokens; here it is read as plain text",
                        ", ".join(found))
    vision, image_tokens, block_tokens, stamps = ref2va.vision_features(VISION_FAMILY, refs)
    ids, tags = ref2va.presentation(processor(VISION_FAMILY).tokenizer, text, refs, image_tokens, block_tokens, stamps, TEXT_TAG, VIDEO_TAG)
    slot = clip.descriptor.get("slot", "text")
    with use_model(ctx, clip, device=encoder_device(ctx, clip.descriptor)) as entry:
        out = api.encode_ids(getattr(entry.module, slot), ids, TapSpec(layers=(LAYER,), prenorm_last=True), vision=vision or None)
    emb = out.embeds
    if emb.ndim == 3:
        emb = emb[0]
    return emb.to(torch.bfloat16).cpu(), torch.tensor(tags, dtype=torch.long)
