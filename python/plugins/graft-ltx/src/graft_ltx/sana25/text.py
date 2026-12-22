"""SANA-Video 2.5 text conditioning (NVlabs/Sana `diffusion/model/qwen/qwen3_vl_text.py`, Apache-2.0): SANA's own
Qwen3-VL-4B-Instruct (its language model only) reads the prompt in the release's chat template; the hidden states after decoder
layers 6, 12, 18, 24, 30 and 36 (`hidden_states[6, 12, ..., 36]`, the last one after the final norm, as transformers gives it)
are concatenated into 15360 features per token. The template's system turn is dropped from the output (its tokens counted
alone, as the release does); at most 1024 tokens remain, a longer prompt is refused.

The release pads on the left and masks the padding; one prompt on its own gives the same features (rotary positions follow the
valid tokens). The release's tokenizer is the stock Qwen3-VL one (no tokens of its own): `<d>` and `</d>` around speech are
plain text there too, and here.
"""

from __future__ import annotations

import graft as g
import torch

from graft_core.toolkit.text import Recipe, TapSpec, encode_with, register_recipe, template

from graft_ltx.sana25 import prompt as P

TEMPLATE = ("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of "
            "the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n")
LAYERS = (6, 12, 18, 24, 30, 36)
WIDTH = 2560  # Qwen3-VL-4B's hidden size; 6 x 2560 = 15360 features
MAX_TOKENS = 1024
RECIPE_ID = "sana_video25.qwen3vl"
SUBTYPE = "qwen3vl_4b"

RECIPE = register_recipe(Recipe(id=RECIPE_ID, version=1, render=template(TEMPLATE), taps=TapSpec(layers=LAYERS, combine="concat"),
                                drop_prefix="system", post="masked_list"))


def features(ctx: g.Context, clip: g.ModelHandle, text: str) -> torch.Tensor:
    """`[1, L, 6 x width]` bf16 on the CPU of one prompt, as given (format it first); 15360 features with SANA's Qwen3-VL-4B (the
    adapter refuses a width the model does not read)."""
    out = encode_with(ctx, clip, RECIPE, [text])
    emb: torch.Tensor = out.embeds[0]
    if emb.shape[0] > MAX_TOKENS:
        raise g.UserError(f"the prompt is {emb.shape[0]} tokens long; SANA-Video 2.5 reads at most {MAX_TOKENS}: shorten it")
    return emb[None].to(torch.bfloat16).cpu()


def conditioning(ctx: g.Context, clip: g.ModelHandle, text: str, arch: str) -> tuple[g.ConditioningValue, str]:
    """The prompt in the release's format (`prompt.format_prompt`: plain text becomes the description section; an empty prompt
    stays empty, the release's negative) encoded, and that text."""
    formatted = P.format_prompt(text)
    emb = features(ctx, clip, formatted)
    ctx.log.info("SANA-Video 2.5 text: %d tokens, |x| mean %.3f", emb.shape[1], float(emb.float().norm(dim=-1).mean()))
    entry = g.CondEntry(cross_attn=emb, extras={"tokens": int(emb.shape[1])})
    return g.ConditioningValue(arch=arch, entries=[entry]), formatted
