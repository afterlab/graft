"""HunyuanVideo 1.5 text conditioning (seam SM8: the family owns its recipes; the runtimes are `graft_core.text`).

As diffusers' `HunyuanVideo15Pipeline.encode_prompt`:

- Qwen2.5-VL-7B (the text model only): the prompt as the user turn after the release's system turn (the Qwen2.5-VL chat
  template, generation prompt added; an empty prompt is " "), `hidden_states[-3]` (the output of decoder layer 25 of 28,
  before the final norm), the first 108 tokens of the rendered template dropped, at most 1000 prompt tokens kept. The
  reference pads to 1108 tokens and masks the pads; the transformer only ever reads the valid tokens (they come first in
  its packed sequence), so the prompt is encoded at its own length here.
- byT5 (the Glyph-SDXL-v2 byT5-small): every quoted text of the prompt (`"..."` or curly quotes), as
  `Text "a". Text "b". ` plus the end token, at most 256 tokens; its last hidden state. The text runtime collapses runs of
  white space (and reads prompt-weight markup) before rendering, so the template adds back the trailing space. A prompt without quotes has no
  glyph tokens (the reference's all-masked zeros).
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_core.text.recipe import template
from graft_core.text.registry import register_recipe
from graft_core.text.spec import Recipe, TapSpec

from graft_hunyuan_video.config import CROP_TOKENS, GLYPH_TOKENS, MAX_TOKENS, SYSTEM_MESSAGE, glyph_text

RECIPE_ID = "hunyuan15"
GLYPH_RECIPE_ID = "hunyuan15.glyph"
TEMPLATE = f"<|im_start|>system\n{SYSTEM_MESSAGE}<|im_end|>\n<|im_start|>user\n{{}}<|im_end|>\n<|im_start|>assistant\n"
TEXT_WIDTH = 3584
GLYPH_WIDTH = 1472

RECIPE = register_recipe(Recipe(id=RECIPE_ID, version=1, render=template(TEMPLATE), taps=TapSpec(layers=(-3,)), padding="none",
                                batch_policy="per_prompt", drop_prefix=CROP_TOKENS, post="masked_list", max_length=MAX_TOKENS + CROP_TOKENS))
GLYPH_RECIPE = register_recipe(Recipe(id=GLYPH_RECIPE_ID, version=1, render=template("{} </s>"), taps=TapSpec(layers=(-1,)),
                                      padding="none", batch_policy="per_prompt", post="masked_list", max_length=GLYPH_TOKENS))


def encode_prompt(ctx: g.Context, clip: g.ModelHandle, text: str, glyph: g.ModelHandle | None = None) -> g.ConditioningValue:
    """One prompt -> Conditioning<hunyuan_video15> with one entry: `cross_attn` [1, L, 3584] (valid tokens only) and,
    when the prompt quotes text and a glyph encoder is given, `extras["glyph"]` [1, Lg, 1472]."""
    from graft_core.text.api import encode_with
    from graft_core.text.encoders import encode_with as encode_t3

    from graft_hunyuan_video.config import ARCH

    out = encode_with(ctx, clip, RECIPE, [text or " "])
    emb: torch.Tensor = out.embeds[0]
    if emb.shape[-1] != TEXT_WIDTH:
        ctx.log.warning("this encoder gives %d-wide states; HunyuanVideo 1.5 reads Qwen2.5-VL-7B's %d", emb.shape[-1], TEXT_WIDTH)
    if emb.shape[0] == 0:
        raise g.UserError("the prompt has no tokens after the template")
    extras: dict[str, Any] = {"tokens": int(emb.shape[0])}
    quoted = glyph_text(text or "")
    if quoted is not None:
        if glyph is None:
            ctx.log.warning("the prompt quotes text; without the byT5 glyph encoder the text is not rendered as glyphs")
        else:
            g_out = encode_t3(ctx, glyph, GLYPH_RECIPE, [quoted])
            gl: torch.Tensor = g_out.embeds[0]
            if gl.shape[-1] != GLYPH_WIDTH:
                ctx.log.warning("the glyph encoder gives %d-wide states; HunyuanVideo 1.5 reads byT5-small's %d", gl.shape[-1], GLYPH_WIDTH)
            extras["glyph"] = gl[None].float().cpu()
            ctx.log.info("glyph text %r: %d byT5 tokens", quoted, gl.shape[0])
    ctx.log.info("HunyuanVideo 1.5 prompt: %d tokens, hidden_states[-3]", emb.shape[0])
    entry = g.CondEntry(cross_attn=emb[None].float().cpu(), extras=extras)
    return g.ConditioningValue(arch=ARCH, entries=[entry])
