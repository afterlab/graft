"""Qwen-Image 2.1 conditioning (diffusers `QwenImage21Pipeline._get_qwen_prompt_embeds`): Qwen3-VL-8B, the raw
template with the system turn "Comprehend and analyze the provided prompt.", the last decoder layer's output before the
final norm, the system turn's tokens dropped, one prompt at its own length (no padding). An empty prompt is " ".

Condition images (ti2i): one `<imageN><|vision_start|><|image_pad|><|vision_end|>` block per picture, joined by a
space, right before the prompt in the user turn; each picture is composited over white for the vision encoder (the VAE
keeps its alpha). The processor expands every pad into one token per 32x32 pixels, i.e. one slot per 2x2 group of
latent tokens; `image_pad_mask` marks those slots for the transformer.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_core.families.qwen_image21.config import SYSTEM_PROMPT
from graft_core.text.registry import register_recipe
from graft_core.text.spec import Recipe, RenderedPrompt, TapSpec
from graft_core.text.vision.processing import IMAGE
from graft_core.text.vision.resize import on_white

SYSTEM_TURN = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
T2I = SYSTEM_TURN + "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
RECIPE_ID = "qwen_image21"


def image_blocks(n: int) -> str:
    return " ".join(f"<image{i}>{IMAGE}" for i in range(1, n + 1))


def render(prompt: str, images: Any = None, videos: Any = None) -> RenderedPrompt:
    if videos:
        raise g.Unsupported("Qwen-Image 2.1 takes condition images, not videos")
    pics = tuple(on_white(p) for p in (images or ()))
    body = image_blocks(len(pics)) + (prompt or " ")
    # The prefix is the system turn alone (the reference drops len(system chat template) tokens, keeping "<|im_start|>user\n").
    return RenderedPrompt(text=T2I.replace("{}", body, 1), images=pics, extras={"prefix": SYSTEM_TURN})


RECIPE = register_recipe(Recipe(id=RECIPE_ID, version=1, render=render, taps=TapSpec(layers=(-1,), prenorm_last=True),
                                padding="none", batch_policy="per_prompt", drop_prefix="system", post="masked_list"))


def encode(ctx: g.Context, clip: g.ModelHandle, text: str, images: list[Any] | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
    """`[1, L, 4096]` float32 on the CPU and, with condition images, the `[L]` bool mask of their slots."""
    from graft_core.text.api import encode_with

    out = encode_with(ctx, clip, RECIPE, [text], images=[list(images)] if images else None)
    slots = out.extras["image_pad_mask"][0].bool().cpu() if images else None
    return out.embeds[0].float().unsqueeze(0).cpu(), slots
