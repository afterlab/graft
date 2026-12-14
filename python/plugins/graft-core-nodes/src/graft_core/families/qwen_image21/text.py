"""Qwen-Image 2.1 text conditioning (diffusers `QwenImage21Pipeline._get_qwen_prompt_embeds`): Qwen3-VL-8B, the raw
template with the system turn "Comprehend and analyze the provided prompt.", the last decoder layer's output before the
final norm, the system turn's tokens dropped, one prompt at its own length (no padding). An empty prompt is " ".

Text-to-image prompts only: condition images in the prompt (vision slots) are IB4's.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_core.families.qwen_image21.config import SYSTEM_PROMPT
from graft_core.text.registry import register_recipe
from graft_core.text.spec import Recipe, RenderedPrompt, TapSpec

SYSTEM_TURN = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
T2I = SYSTEM_TURN + "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
RECIPE_ID = "qwen_image21"


def render(prompt: str, images: Any = None, videos: Any = None) -> RenderedPrompt:
    if images:
        raise g.Unsupported("condition images in the Qwen-Image 2.1 prompt arrive with the edit nodes")
    # The prefix is the system turn alone (the reference drops len(system chat template) tokens, keeping "<|im_start|>user\n").
    return RenderedPrompt(text=T2I.replace("{}", prompt or " ", 1), extras={"prefix": SYSTEM_TURN})


RECIPE = register_recipe(Recipe(id=RECIPE_ID, version=1, render=render, taps=TapSpec(layers=(-1,), prenorm_last=True),
                                padding="none", batch_policy="per_prompt", drop_prefix="system", post="masked_list"))


def encode(ctx: g.Context, clip: g.ModelHandle, text: str) -> torch.Tensor:
    """[1, L, 4096] float32 on the CPU."""
    from graft_core.text.api import encode_with

    out = encode_with(ctx, clip, RECIPE, [text])
    return out.embeds[0].float().unsqueeze(0).cpu()
