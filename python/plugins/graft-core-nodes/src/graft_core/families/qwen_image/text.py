"""Qwen-Image text conditioning (diffusers `QwenImagePipeline._get_qwen_prompt_embeds`): Qwen2.5-VL-7B, the raw
template with the release's system turn, the last hidden state (after the final norm), the template's first 34 tokens
dropped, at most 1024 prompt tokens, one prompt at its own length. An empty prompt is " " (the reference's negative
prompt)."""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_core.families.qwen_image import config as C
from graft_core.text.registry import register_recipe
from graft_core.text.spec import Recipe, RenderedPrompt, TapSpec

TEMPLATE = (f"<|im_start|>system\n{C.SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{{}}<|im_end|>\n"
            "<|im_start|>assistant\n")
RECIPE_ID = "qwen_image"


def render(prompt: str, images: Any = None, videos: Any = None) -> RenderedPrompt:
    if images:
        raise g.Unsupported("condition images in a Qwen-Image prompt are the edit models' (Qwen-Image-Edit)")
    return RenderedPrompt(text=TEMPLATE.replace("{}", prompt or " ", 1))


RECIPE = register_recipe(Recipe(id=RECIPE_ID, version=1, render=render, taps=TapSpec(layers=(-1,)), padding="none",
                                batch_policy="per_prompt", drop_prefix=C.DROP_TOKENS, post="masked_list",
                                max_length=C.MAX_TOKENS + C.DROP_TOKENS))


def encode(ctx: g.Context, clip: g.ModelHandle, text: str) -> torch.Tensor:
    """[1, L, 3584] float32 on the CPU."""
    from graft_core.text.api import encode_with

    out = encode_with(ctx, clip, RECIPE, [text])
    return out.embeds[0].float().unsqueeze(0).cpu()
