"""MOSS-SoundEffect prompt encoding: Qwen3-1.7B read as the release's `Qwen3TextEncoder` does (the last hidden state, after the
final norm; no chat template, no special tokens), right-padded to 512 tokens with the padding rows zeroed. The DiT cross-attends
all 512 rows, zeros included. A prompt gets ` duration: X.Xs` appended (as trained); an empty prompt is 512 zero rows.

Re-expressed from OpenMOSS/MOSS-TTS `moss_soundeffect_v2` (Apache-2.0, SOURCE.md): `pipeline_moss_soundeffect.py`, `WanPrompter`.
"""

from __future__ import annotations

import html
import re
from dataclasses import replace

import graft as g
import torch

from graft_core.toolkit.text import Recipe, TapSpec, register_recipe, template

TOKENS = 512
WIDTH = 2048
SLOT = "qwen"
SUBTYPE = "qwen3_1.7b"

RECIPE = register_recipe(Recipe(id="moss_sfx", version=1, render=template("{}"), taps=TapSpec(layers=(-1,)), padding="right",
                                max_length=TOKENS, post="times_mask"))


def clean(text: str) -> str:
    """HTML entities decoded (twice, as the release's prompter does) and runs of whitespace collapsed."""
    return re.sub(r"\s+", " ", html.unescape(html.unescape(text or ""))).strip()


def prompt_text(text: str, seconds: float = 0.0) -> str:
    """The text the encoder reads: the prompt, then `duration: X.Xs` when `seconds` is above 0."""
    text = (text or "").strip()
    if seconds > 0:
        text = f"{text} duration: {round(float(seconds), 1):.1f}s"
    return clean(text)


def encode(ctx: g.Context, clip: g.ModelHandle, text: str, seconds: float = 0.0) -> torch.Tensor:
    """`[1, 512, width]` float32 on the CPU (width 2048 for Qwen3-1.7B)."""
    from graft_core.toolkit.text import encode_with

    empty = not (text or "").strip()
    prompt = "-" if empty else prompt_text(text, seconds)  # no tokens: every row is a zeroed padding row (the encoder only gives the width)
    # The runtime strips weight markup ((..), [..]) from a prompt; the release reads the text as written, so the recipe renders it raw.
    raw = replace(RECIPE, render=lambda _plain, images=None, videos=None: RECIPE.render(prompt, images, videos))
    states = encode_with(ctx, clip, raw, ["-"]).embeds
    states = states[0] if isinstance(states, (list, tuple)) else states
    states = states if states.ndim == 3 else states.unsqueeze(0)
    states = states[:1].float().cpu()
    return states * 0.0 if empty else states
