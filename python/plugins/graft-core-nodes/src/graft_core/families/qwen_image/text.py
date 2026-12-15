"""Qwen-Image text conditioning (diffusers `QwenImagePipeline._get_qwen_prompt_embeds`): Qwen2.5-VL-7B, the raw
template with the release's system turn, the last hidden state (after the final norm), the template's first 34 tokens
dropped, at most 1024 prompt tokens, one prompt at its own length. An empty prompt is " " (the reference's negative
prompt).

Edit 2509 / 2511 (`QwenImageEditPlusPipeline._get_qwen_prompt_embeds`): the edit system turn, one
"Picture N: <vision>" block per condition picture before the prompt, each picture at the 384x384 area (sides multiples
of 32, Lanczos) before the processor's own patch-grid resize, 64 tokens dropped, no truncation (recipe `qwen_image.edit`;
the same template, rule and drop as T2's Edit-Plus oracle check in vision_check.py)."""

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

EDIT_TEMPLATE = (f"<|im_start|>system\n{C.EDIT_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{{}}<|im_end|>\n"
                 "<|im_start|>assistant\n")
EDIT_RECIPE_ID = "qwen_image.edit"


def _condition_picture(image: Any) -> Any:
    from graft_core.text.vision import resize

    return resize.area(image, C.CONDITION_AREA, C.AREA_MULTIPLE)


def _edit_render() -> Any:
    from graft_core.text.recipe import template
    from graft_core.text.vision.processing import IMAGE

    return template(EDIT_TEMPLATE, image_block="Picture {i}: " + IMAGE, image_rule=_condition_picture)


def render_edit(prompt: str, images: Any = None, videos: Any = None) -> RenderedPrompt:
    if videos:
        raise g.Unsupported("Qwen-Image-Edit reads pictures, not videos")
    return _edit_render()(prompt or " ", images, None)


EDIT_RECIPE = register_recipe(Recipe(id=EDIT_RECIPE_ID, version=1, render=render_edit, taps=TapSpec(layers=(-1,)), padding="none",
                                     batch_policy="per_prompt", drop_prefix=C.EDIT_DROP_TOKENS, post="masked_list"))


def encode(ctx: g.Context, clip: g.ModelHandle, text: str) -> torch.Tensor:
    """[1, L, 3584] float32 on the CPU."""
    from graft_core.text.api import encode_with

    out = encode_with(ctx, clip, RECIPE, [text])
    return out.embeds[0].float().unsqueeze(0).cpu()


def encode_edit(ctx: g.Context, clip: g.ModelHandle, text: str, pictures: list[Any]) -> torch.Tensor:
    """[1, L, 3584] float32 on the CPU: the edit prompt with its condition pictures (Graft images `[1, H, W, C]`)."""
    from graft_core.text.api import encode_with

    if clip.descriptor.get("vision") == "off" and pictures:
        raise g.UserError("the text encoder has vision off: set Load text encoder's vision to auto so it reads the edit pictures")
    out = encode_with(ctx, clip, EDIT_RECIPE, [text], images=[list(pictures)] if pictures else None)
    return out.embeds[0].float().unsqueeze(0).cpu()
