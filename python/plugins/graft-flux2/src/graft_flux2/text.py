"""FLUX.2 klein text conditioning (seam SM8: the family owns its recipe; the decoder-LLM runtime is `graft_core.text`).

As diffusers' `Flux2KleinPipeline._get_qwen3_prompt_embeds`: the prompt as one user turn of the Qwen3 chat template with
thinking off (`enable_thinking=False`, generation prompt added), right-padded to 512 tokens (truncated past that), pads
masked inside the encoder and kept in the output; the hidden states after decoder layers 9, 18 and 27 (transformers'
`hidden_states[9, 18, 27]`) concatenated per token: `[1, 512, 3 * hidden]` = 7680 for Qwen3-4B (klein 4B), 12288 for
Qwen3-8B (klein 9B). Only 27 of the encoder's 36 layers are built.
"""

from __future__ import annotations

from graft_core.text.recipe import chat, template
from graft_core.text.registry import register_recipe
from graft_core.text.spec import Recipe, TapSpec

RECIPE_ID = "flux2.klein"
MAX_LENGTH = 512
LAYERS = (9, 18, 27)


def klein_recipe(max_length: int = MAX_LENGTH) -> Recipe:
    return Recipe(id=RECIPE_ID if max_length == MAX_LENGTH else f"{RECIPE_ID}.{max_length}", version=1,
                  render=chat("qwen3", enable_thinking=False), taps=TapSpec(layers=LAYERS, combine="concat"), padding="right",
                  max_length=max_length, post="keep_pads")


RECIPE = register_recipe(klein_recipe())

DEV_RECIPE_ID = "flux2.dev"
DEV_SYSTEM = ("You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, "
              "object\nattribution and actions without speculation.")


def dev_recipe(max_length: int = MAX_LENGTH) -> Recipe:
    """FLUX.2 dev's reference conditioning: the system and the user turn of the Mistral-Small-3 chat format (no generation prompt),
    taps 10, 20 and 30 concatenated (15360 wide), right padding to `max_length` with the pads kept."""
    return Recipe(id=DEV_RECIPE_ID if max_length == MAX_LENGTH else f"{DEV_RECIPE_ID}.{max_length}", version=1,
                  render=template(f"<s>[SYSTEM_PROMPT]{DEV_SYSTEM}[/SYSTEM_PROMPT][INST]{{}}[/INST]"),
                  taps=TapSpec(layers=(10, 20, 30), combine="concat"), padding="right", max_length=max_length, post="keep_pads")


DEV_RECIPE = dev_recipe()
