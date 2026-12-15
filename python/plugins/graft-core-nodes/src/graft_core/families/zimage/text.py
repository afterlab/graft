"""Z-Image text conditioning: Qwen3-4B, the chat template with thinking on, the second-to-last hidden state, at most 512
tokens, padding removed (one [L, 2560] sequence per prompt): diffusers `ZImagePipeline._encode_prompt`."""

from __future__ import annotations

from graft_core.families.zimage.config import MAX_TOKENS
from graft_core.text.recipe import chat
from graft_core.text.registry import register_recipe
from graft_core.text.spec import Recipe, TapSpec

RECIPE = register_recipe(Recipe(id="zimage", version=1, render=chat("qwen3", enable_thinking=True), taps=TapSpec(layers=(-2,)),
                                padding="right", max_length=MAX_TOKENS, post="masked_list"))
