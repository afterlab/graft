"""Wan text conditioning: umT5-XXL, the reference recipe (`text.encoders.umt5.wan_recipe`: `</s>` appended, at most 512
tokens, right-padded with the padding zeroed; the network zero-pads to 512 the same way), after the reference pipeline's
prompt clean-up (HTML entities decoded, runs of whitespace collapsed)."""

from __future__ import annotations

import html
import re

import graft as g
import torch

from graft_core.text.encoders.umt5 import wan_recipe
from graft_core.text.registry import register_recipe

RECIPE = register_recipe(wan_recipe())
RECIPE_ID = RECIPE.id


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(html.unescape(text or ""))).strip()


def encode(ctx: g.Context, clip: g.ModelHandle, text: str) -> torch.Tensor:
    """[1, 512, 4096] float32 on the CPU."""
    from graft_core.text.encoders import encode_with

    out = encode_with(ctx, clip, RECIPE, [clean(text)])
    states = out.embeds[0] if isinstance(out.embeds, (list, tuple)) else out.embeds[:1]
    states = states if states.ndim == 3 else states.unsqueeze(0)
    return states.float().cpu()
