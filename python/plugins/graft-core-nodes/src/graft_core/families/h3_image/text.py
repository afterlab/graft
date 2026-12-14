"""MiniMax H3-Image edit conditioning: the presentation of the pictures and the prompt (diffusers
`MiniMaxH3ImageEditTextEncoderStep` / `MiniMaxH3ImageEditVaeEncoderStep`, Apache-2.0).

Per picture i (from 1): the tokens of "Picture i: " (tagged text), then a vision block `<|vision_start|>` + one
`<|image_pad|>` per merged patch + `<|vision_end|>` (tagged image), then the prompt's tokens (text); no chat template, no
special tokens, read at hidden_states[50] (the H3 recipe's tap) with the pictures through Qwen3-VL's vision tower. The
vision copy of a picture has a short edge of 1024; the VAE copy keeps the picture's size when its short edge is within
1024-2048 (else scaled to the nearer bound), both rounded to 32, and is encoded by the H3-Image VAE (the posterior mean)
into a reference latent of its own size.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_core.families.h3.text import LAYER, RELEASE_ONLY_TOKENS, TEXT_TAG
from graft_core.families.h3_image import config as C
from graft_core.families.minimax_dit.network import IMAGE_TAG
from graft_core.text.spec import TapSpec

FAMILY = "qwen3_vl"  # the conditioner's vision processor and tokenizer
VISION_START, IMAGE_PAD, VISION_END = "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"


def presentation(tok: Any, prompt: str, pads: list[int]) -> tuple[list[int], list[int]]:
    """Token ids and modality tags of the edit presentation for pictures with `pads` image-pad tokens each."""
    ids: list[int] = []
    tags: list[int] = []
    start, pad, end = (tok.convert_tokens_to_ids(t) for t in (VISION_START, IMAGE_PAD, VISION_END))
    for i, n in enumerate(pads):
        label = tok(f"Picture {i + 1}: ", add_special_tokens=False)["input_ids"][: C.MAX_TOKENS]
        block = [start] + [pad] * n + [end]
        ids += label + block
        tags += [TEXT_TAG] * len(label) + [IMAGE_TAG] * len(block)
    words = tok(prompt, add_special_tokens=False)["input_ids"][: C.MAX_TOKENS]
    ids += words
    tags += [TEXT_TAG] * len(words)
    return ids, tags


def sized(pictures: list[Any]) -> tuple[list[Any], list[Any]]:
    """(reference copies, vision copies) of the pictures as PIL images (module docstring)."""
    from graft_core.text.vision.processing import to_pil
    from graft_core.text.vision.resize import stretch

    refs, vision = [], []
    for pic in pictures:
        pil = to_pil(pic).convert("RGB")
        if min(pil.size) < C.CANVAS_MULTIPLE:
            raise g.UserError(f"a picture needs at least {C.CANVAS_MULTIPLE} pixels on each side, got {pil.size[0]}x{pil.size[1]}")
        refs.append(stretch(pil, *C.bound_short_edge(*pil.size, *C.REFERENCE_SHORT_EDGE)))
        vision.append(stretch(pil, *C.bound_short_edge(*pil.size, *C.VISION_SHORT_EDGE)))
    return refs, vision


def encode_edit(ctx: g.Context, clip: g.ModelHandle, text: str, vision_pictures: list[Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """[L, 5120] states (bf16, CPU) and [L] modality tags of the presentation."""
    from graft_core.loading.memory import encoder_device
    from graft_core.loras.engine import use_model
    from graft_core.text import api
    from graft_core.text.vision.processing import processor

    if clip.descriptor.get("arch") not in (None, "h3_image"):
        raise g.UserError(f"this text encoder was loaded for {clip.descriptor.get('arch')}, not h3_image")
    found = [t for t in RELEASE_ONLY_TOKENS if t in text]
    if found:
        ctx.log.warning("the prompt contains %s, which MiniMax's own tokenizer reads as special tokens; here it is read as plain text",
                        ", ".join(found))
    vision = api.vision_inputs(FAMILY, images=vision_pictures)
    pads = [api.tokens_per_image(FAMILY, grid) for grid in vision["image_grid_thw"]]
    ids, tags = presentation(processor(FAMILY).tokenizer, text, pads)
    slot = clip.descriptor.get("slot", "text")
    with use_model(ctx, clip, device=encoder_device(ctx, clip.descriptor)) as entry:
        out = api.encode_ids(getattr(entry.module, slot), ids, TapSpec(layers=(LAYER,), prenorm_last=True), vision=vision)
    emb = out.embeds
    if emb.ndim == 3:
        emb = emb[0]
    return emb.to(torch.bfloat16).cpu(), torch.tensor(tags, dtype=torch.long)
