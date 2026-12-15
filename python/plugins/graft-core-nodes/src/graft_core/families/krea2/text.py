"""Krea 2 text conditioning (diffusers `Krea2Pipeline.get_text_hidden_states`): Qwen3-VL-4B, the Qwen-Image system
prefix, a fixed-length block `[prefix | prompt | pads | suffix]` (the prompt padded to 512 + 34 - 5 tokens, then the
5-token assistant suffix), positions that count only real tokens (pads do not advance them, on all three mRoPE axes),
hidden states 2, 5, ..., 35 stacked per token, the 34 prefix tokens dropped.

The transformer masks padded text keys everywhere and reads no padded lane back, so the pads are removed after encoding:
one prompt is `[1, L, K * D]` (L = its own tokens plus the suffix, K = 12 states of D = 2560) and the network sees the
same values without 500 masked keys. Prompts longer than 507 tokens are cut there, as the reference truncates them.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_core.families.krea2 import config as C
from graft_core.text.registry import register_recipe
from graft_core.text.spec import Recipe, RenderedPrompt, TapSpec

PREFIX = ("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships "
          "of the objects and background:<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
TOKENIZER = "qwen3_vl"
RECIPE_ID = "krea2"
_HEAD = C.MAX_TOKENS + C.PREFIX_TOKENS - C.SUFFIX_TOKENS  # prefix + prompt tokens the reference keeps


def _truncated(prompt: str) -> str:
    """The prompt cut where the reference's tokenizer truncation cuts `prefix + prompt` (after 541 tokens)."""
    from graft_core.text.tokenize import tokenizer

    enc = tokenizer(TOKENIZER)(PREFIX + prompt, add_special_tokens=False, return_offsets_mapping=True)
    if len(enc["input_ids"]) <= _HEAD:
        return prompt
    return (PREFIX + prompt)[: enc["offset_mapping"][_HEAD][0]][len(PREFIX):]


def render(prompt: str, images: Any = None, videos: Any = None) -> RenderedPrompt:
    if images or videos:
        raise g.Unsupported("reference images in the Krea 2 prompt arrive with Krea 2 reference editing")
    body = _truncated(prompt)
    return RenderedPrompt(text=PREFIX + body + SUFFIX, extras={"middle": PREFIX + body})


RECIPE = register_recipe(Recipe(id=RECIPE_ID, version=1, render=render, taps=TapSpec(layers=C.TEXT_LAYERS, combine="stack"),
                                padding="middle", positions="cumulative_valid", batch_policy="batched", drop_prefix=C.PREFIX_TOKENS,
                                post="masked_list", max_length=C.MAX_TOKENS + C.PREFIX_TOKENS))


def flat(states: torch.Tensor) -> torch.Tensor:
    """[K, L, D] (one prompt of the stack recipe) -> [1, L, K * D]."""
    k, length, d = states.shape
    return states.permute(1, 0, 2).reshape(1, length, k * d)


def encode(ctx: g.Context, clip: g.ModelHandle, text: str) -> torch.Tensor:
    """[1, L, 12 * 2560] in the encoder's compute dtype (bf16), on the CPU."""
    from graft_core.text.api import encode_with

    out = encode_with(ctx, clip, RECIPE, [text])
    return flat(out.embeds[0]).cpu()
