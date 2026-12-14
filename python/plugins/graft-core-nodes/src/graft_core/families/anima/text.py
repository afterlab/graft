"""Anima prompt encoding (diffusers' `AnimaTextEncoderStep`): the prompt as plain text through Qwen3 0.6B, the final
norm's hidden states (no chat template, no special tokens, at most 512 tokens), plus the T5 v1.1 token ids of the same text
(with </s>) that the LLM adapter uses as queries. Danbooru tags pass as written.

Prompt weights: `(tag:1.4)`, `(tag)`, `[tag]` and `\\(` escapes are parsed (conditioning/prompt.py); the weight of
each T5 token scales its adapter output token (weights need to be larger than SDXL's, as the model card says). Qwen3 reads
the text with the markup removed. Without markup both sides read the prompt exactly as written.

The recipe `anima` (registered for LoadTextEncoder) taps the final norm, so the whole decoder is built.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from graft_core.conditioning.prompt import parse_prompt
from graft_core.text.recipe import template
from graft_core.text.registry import register_recipe
from graft_core.text.spec import Recipe, TapSpec

MAX_TOKENS = 512
SLOT = "qwen"
SUBTYPE = "qwen3_06b"

RECIPE = register_recipe(Recipe(id="anima", version=1, render=template("{}"), taps=TapSpec(layers=(-1,)), padding="none",
                                post="masked_list", max_length=MAX_TOKENS))


@dataclass
class AnimaText:
    qwen: torch.Tensor  # [1, L, D] final-norm states (L >= 1; an empty prompt is one zero token)
    t5_ids: torch.Tensor  # [1, N] long, ends with </s>
    t5_weights: torch.Tensor | None  # [1, N] float, None when every weight is 1
    qwen_tokens: int
    weighted: bool


def split_weights(text: str) -> tuple[str, list[float]]:
    """The text without markup and one weight per character (BREAK is dropped: there are no chunks)."""
    plain, weights = [], []
    for seg in parse_prompt(text):
        if seg.is_break:
            continue
        plain.append(seg.text)
        weights.extend([seg.weight] * len(seg.text))
    return "".join(plain), weights


def t5_tokens(text: str, weights: list[float]) -> tuple[torch.Tensor, torch.Tensor | None]:
    from graft_core.configs import t5_tokenizer

    enc = t5_tokenizer()(text, max_length=MAX_TOKENS, truncation=True, return_offsets_mapping=True)
    ids = torch.tensor([enc["input_ids"]], dtype=torch.long)
    w = []
    for start, end in enc["offset_mapping"]:
        span = weights[start:end] if end > start else []
        w.append(max(span, key=lambda v: abs(v - 1.0)) if span else 1.0)
    if all(abs(v - 1.0) < 1e-9 for v in w):
        return ids, None
    return ids, torch.tensor([w], dtype=torch.float32)


@torch.inference_mode()
def qwen_states(module, text: str) -> tuple[torch.Tensor, int]:
    """Final-norm hidden states `[1, L, D]` (float32, CPU) of a LoadTextEncoder text module; `[1, 1, D]` zeros for an
    empty prompt (diffusers masks its single placeholder token to zero, so the adapter's cross attention gives 0)."""
    from graft_core.text.run import forward_taps
    from graft_core.text.tokenize import tokenizer

    tok = tokenizer(module.tokenizer_name)
    ids = tok(text, add_special_tokens=False)["input_ids"][:MAX_TOKENS]
    if not ids:
        return torch.zeros(1, 1, module.info.hidden), 0
    layers = module.info.layers
    if module.built < layers:
        raise ValueError(f"the text encoder was built with {module.built} of {layers} layers; Anima reads the last one")
    where = "norm" if module.info.has_norm else "layer"
    state = forward_taps(module, torch.tensor([ids], dtype=torch.long), None, None, [(layers, where, layers - 1)])[0]
    return state[:1].float().cpu(), len(ids)


def encode(ctx, clip, text: str) -> AnimaText:
    from graft_core.loading.memory import encoder_device
    from graft_core.loras.engine import use_model

    plain, weights = split_weights(text)
    ids, w = t5_tokens(plain, weights)
    slot = clip.descriptor.get("slot", SLOT)
    with use_model(ctx, clip, device=encoder_device(ctx, clip.descriptor)) as entry:
        states, n = qwen_states(getattr(entry.module, slot), plain)
    return AnimaText(qwen=states, t5_ids=ids, t5_weights=w, qwen_tokens=n, weighted=w is not None)
