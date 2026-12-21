"""The two autoregressive stages: ABC planning and semantic codec tokens, one token at a time on a key/value cache.

The logits arithmetic follows upstream `sampling.py` (multimodal-art-projection/YuE, Apache-2.0): only the stage's
vocabulary and its end token are allowed, the end token is held back for `min_tokens`, a windowed repetition penalty,
temperature, top-k, then top-p. Classifier-free guidance runs a second cache on the negative prompt and mixes the
logits in the model dtype before the float32 upcast; mode `off` keeps upstream's bf16 scores and its top-p floor of 3.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from graft_core.toolkit.sampling import cfg_mix

from graft_music.yue2.network import KVCache, YuE2
from graft_music.yue2.protocol import ABC_END, CODEC_OFFSET, CODEC_SIZE, CONTEXT, EOD, MUSIC_END, Sampling


def window_penalty(scores: torch.Tensor, recent: list[int], penalty: float) -> torch.Tensor:
    if penalty == 1.0 or not recent:
        return scores
    ids = torch.as_tensor(recent, dtype=torch.long, device=scores.device).reshape(1, -1)
    freq = torch.zeros_like(scores).scatter_add_(-1, ids, torch.ones_like(ids, dtype=scores.dtype))
    alpha = penalty ** freq
    return torch.where(scores < 0, scores * alpha, scores / alpha)


def distribution(logits: torch.Tensor, s: Sampling, history: list[int], step: int, phase: str, legacy_off: bool = False) -> torch.Tensor:
    scores = logits.clone() if legacy_off else logits.float().clone()
    end = ABC_END if phase == "abc" else MUSIC_END
    allowed = torch.full_like(scores, float("-inf"))
    if phase == "abc":
        allowed[..., :EOD] = 0
    else:
        allowed[..., CODEC_OFFSET:CODEC_OFFSET + CODEC_SIZE] = 0
    allowed[..., end] = 0
    scores = scores + allowed
    if step < s.min_tokens:
        scores[..., end] = -torch.inf
    scores = window_penalty(scores, history[-s.penalty_window:], s.repetition_penalty)
    if s.temperature == 0:
        return scores
    if s.temperature != 1:
        scores = scores / s.temperature
    threshold = scores.topk(min(s.top_k, scores.shape[-1])).values[..., -1, None]
    scores = scores.masked_fill(scores < threshold, -torch.inf)
    if s.top_p < 1:
        values, indices = scores.sort(descending=True)
        probs = values.softmax(-1)
        removed = probs.cumsum(-1) - probs > s.top_p
        removed[..., :3 if legacy_off else 1] = False
        values = values.masked_fill(removed, -torch.inf)
        scores = values.scatter(-1, indices, values)
    return scores


@torch.inference_mode()
def generate(model: YuE2, prefix: list[int], s: Sampling, seed: int, phase: str, *, negative: list[int] | None = None,
             cfg: float = 1.0, legacy_off: bool = False, check: Callable[[], None] | None = None,
             progress: Callable[[int, int], None] | None = None) -> tuple[list[int], bool]:
    """Sample up to `s.max_tokens` tokens after `prefix`; returns them (without the end token) and whether the budget
    ran out before the end token (truncated)."""
    if len(prefix) + s.max_tokens > CONTEXT or (negative is not None and len(negative) + s.max_tokens > CONTEXT):
        raise ValueError(f"the prompt plus {s.max_tokens} tokens exceeds the {CONTEXT}-token context")
    if cfg != 1.0 and negative is None:
        raise ValueError("guidance needs a negative prompt")
    device = model.device
    gen_device = device if device.type in ("cpu", "cuda") else torch.device("cpu")
    generator = torch.Generator(device=gen_device).manual_seed(int(seed))
    end = ABC_END if phase == "abc" else MUSIC_END

    def prefill(ids: list[int]):
        cache = KVCache(model, len(ids) + s.max_tokens)
        return model.ar_forward(torch.tensor([ids], device=device), cache), cache

    cond, cache = prefill(prefix)
    uncond, neg_cache = prefill(negative) if cfg != 1.0 else (None, None)
    history: list[int] = []
    for step in range(s.max_tokens):
        if check is not None:
            check()
        logits = cond if uncond is None else cfg_mix(cond, uncond, cfg)
        scores = distribution(logits, s, history, step, phase, legacy_off)
        if s.temperature == 0:
            next_id = scores.argmax(-1, keepdim=True)
        else:
            probs = scores.float().softmax(-1)
            next_id = torch.multinomial(probs.to(gen_device), 1, generator=generator).to(device)
        token = int(next_id.item())
        if progress is not None:
            progress(step + 1, s.max_tokens)
        if token == end:
            return history, False
        history.append(token)
        if step + 1 < s.max_tokens:
            cond = model.ar_forward(next_id.view(1, 1), cache)
            if neg_cache is not None:
                uncond = model.ar_forward(next_id.view(1, 1), neg_cache)
    return history, True
