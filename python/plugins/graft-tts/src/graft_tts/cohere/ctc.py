"""CTC forced alignment and token merging, the two torchaudio functions that transformers' Cohere processor calls to time words.

Graft ships no torchaudio, so these are written in numpy (a Viterbi pass over the usual blank-interleaved states) and put into the
processor module by `install()`. They return what torchaudio's `forced_align` and `merge_tokens` return, for what the processor uses of it."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import torch

NEG = -1e30


class TokenSpan(NamedTuple):
    token: int
    start: int
    end: int
    score: float


def forced_align(log_probs: torch.Tensor, targets: torch.Tensor, blank: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """The most likely frame-by-frame labelling of `targets` (the blank between labels allowed, a label repeated over frames allowed).

    log_probs: [1, T, C] log-probabilities; targets: [1, L] class ids (no blank). Returns (labels [1, T] int64 with the blank where the
    path is on one, scores [1, T] float32: the log-probability of each frame's label). Needs T >= L + the adjacent repeats of targets."""
    if log_probs.ndim != 3 or log_probs.shape[0] != 1 or targets.ndim != 2 or targets.shape[0] != 1:
        raise ValueError("forced_align takes one sequence: log_probs [1, T, C] and targets [1, L]")
    lp = log_probs[0].detach().float().cpu().numpy().astype(np.float64)
    tg = targets[0].detach().cpu().numpy().astype(np.int64)
    frames, count = lp.shape[0], tg.shape[0]
    if count == 0:
        raise ValueError("forced_align needs at least one target")
    repeats = int((tg[1:] == tg[:-1]).sum())
    if frames < count + repeats:
        raise ValueError(f"{frames} frames are too few for {count} targets with {repeats} adjacent repeats")
    states = 2 * count + 1
    ext = np.full(states, blank, dtype=np.int64)
    ext[1::2] = tg
    emit = lp[:, ext]
    skip = np.zeros(states, dtype=bool)  # a label state may be entered from two states back unless that label repeats the one before
    skip[3::2] = ext[3::2] != ext[1:-2:2]
    alpha = np.full(states, NEG)
    alpha[0], alpha[1] = emit[0, 0], emit[0, 1]
    back = np.zeros((frames, states), dtype=np.int8)
    for t in range(1, frames):
        stay = alpha
        one = np.concatenate([[NEG], alpha[:-1]])
        two = np.concatenate([[NEG, NEG], alpha[:-2]])
        two = np.where(skip, two, NEG)
        choices = np.stack([stay, one, two])
        pick = choices.argmax(axis=0)
        back[t] = pick
        alpha = np.maximum(choices.max(axis=0) + emit[t], NEG)
    state = states - 1 if alpha[states - 1] >= alpha[states - 2] else states - 2
    path = np.empty(frames, dtype=np.int64)
    for t in range(frames - 1, -1, -1):
        path[t] = state
        state -= int(back[t, state])
    labels = ext[path]
    scores = lp[np.arange(frames), labels]
    return torch.from_numpy(labels)[None], torch.from_numpy(scores.astype(np.float32))[None]


def merge_tokens(tokens: torch.Tensor, scores: torch.Tensor, blank: int = 0) -> list[TokenSpan]:
    """The runs of one label in an alignment, blanks dropped: a TokenSpan per run (start inclusive, end exclusive, mean score)."""
    labels = tokens.tolist()
    spans: list[TokenSpan] = []
    start = 0
    while start < len(labels):
        end = start
        while end < len(labels) and labels[end] == labels[start]:
            end += 1
        if labels[start] != blank:
            spans.append(TokenSpan(labels[start], start, end, float(scores[start:end].mean())))
        start = end
    return spans


def install() -> Any:
    """Puts these two into transformers' Cohere processor module (it imports torchaudio's when torchaudio exists, else has none); returns the module."""
    from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as module

    module.forced_align = forced_align
    module.merge_tokens = merge_tokens
    return module
