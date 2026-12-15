"""MOSS-Image text conditioning (seam SM8: the family owns its recipe): as OpenMOSS `MOSSImagePipeline.encode_prompt`, the
prompt as one user turn of the Qwen3.5 chat template with `enable_thinking=True` and the generation prompt, at most 4096
tokens, one unpadded forward per prompt (Qwen3.5's Gated DeltaNet layers would see padding), the final-norm output
(`last_hidden_state`): one [L, 4096] sequence per prompt. Natural language, tag lists and JSON layouts pass through as
they are."""

from __future__ import annotations

from graft_core.text.recipe import chat
from graft_core.text.registry import register_recipe
from graft_core.text.spec import Recipe, TapSpec

RECIPE_ID = "moss"
MAX_TOKENS = 4096

RECIPE = register_recipe(Recipe(id=RECIPE_ID, version=1, render=chat("qwen3_5", enable_thinking=True), taps=TapSpec(layers=(-1,)),
                                padding="none", batch_policy="per_prompt", max_length=MAX_TOKENS, post="masked_list"))
