"""Ideogram 4.6 conditioning (diffusers `Ideogram46Pipeline.encode_prompt`): Qwen3-VL-8B on one user turn
`<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n` (no system turn), the hidden states of decoder layers 0, 3,
..., 33 and 35 (the last one before the final norm), per token interleaved as [hidden, layer] into 13 x 4096 features, one
prompt at its own length (no padding), at most 2048 tokens.

With references the pipeline leaves the generation prompt (`<|im_start|>assistant\n`, three tokens) out, as the reference
tokens continue the user turn. The encoder is causal, so those three tokens change nothing before them: the conditioning
carries their count (`SUFFIX`) and the adapter drops them from an entry that has references.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_core.families.ideogram46 import config as C
from graft_core.text.recipe import template
from graft_core.text.registry import register_recipe
from graft_core.text.spec import Recipe, TapSpec

RECIPE_ID = "ideogram46"
SUFFIX = "ideogram46.suffix"  # extra: the tokens of the generation prompt at the end of the text (left out with references)
SUFFIX_TOKENS = 3  # <|im_start|>, assistant, \n
# transformers' hidden_states indexes: i is the output of decoder layer i - 1; 36 (the layer count) with prenorm_last is the
# last layer's output before the final norm.
TAPS = tuple(layer + 1 for layer in C.TAP_LAYERS)

RECIPE = register_recipe(Recipe(id=RECIPE_ID, version=1, render=template(C.TEMPLATE), taps=TapSpec(layers=TAPS, prenorm_last=True, combine="stack"),
                                padding="none", batch_policy="per_prompt", post="masked_list"))


def interleave(stack: torch.Tensor) -> torch.Tensor:
    """`[K, L, D]` taps -> `[L, D * K]` (the pipeline's `stack(...).permute(1, 2, 3, 0)`: feature d * K + k)."""
    k, length, d = stack.shape
    return stack.permute(1, 2, 0).reshape(length, d * k)


def encode(ctx: g.Context, clip: g.ModelHandle, text: str) -> torch.Tensor:
    """`[1, L, 53248]` float32 on the CPU; a prompt of more than 2048 tokens is refused."""
    from graft_core.text.api import encode_with

    out = encode_with(ctx, clip, RECIPE, [text])
    features = interleave(out.embeds[0].float())
    if features.shape[0] > C.MAX_TEXT_TOKENS:
        raise g.UserError(f"the prompt is {features.shape[0]} tokens long; Ideogram 4.6 reads at most {C.MAX_TEXT_TOKENS} "
                          "(its template included): shorten it")
    return features.unsqueeze(0).cpu()


def conditioning(features: torch.Tensor, arch: str) -> g.ConditioningValue:
    return g.ConditioningValue(arch=arch, entries=[g.CondEntry(cross_attn=features, extras={SUFFIX: SUFFIX_TOKENS})])


def text_of(entry: Any) -> torch.Tensor:
    """The text features an entry feeds the network: without the generation prompt when it carries references."""
    from graft_core.conditioning import references

    context = entry.cross_attn
    cut = int((entry.extras or {}).get(SUFFIX, 0))
    if cut and references.of(entry):
        context = context[:, :-cut]
    return context
