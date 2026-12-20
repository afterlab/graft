"""Classifier-free guidance: the one place with its formula, for the shared sampler and for the networks with a sampler of their own."""

from __future__ import annotations

import torch


def cfg_mix(cond: torch.Tensor, uncond: torch.Tensor, scale: float, *, from_cond: bool = False, less: torch.Tensor | None = None) -> torch.Tensor:
    """`uncond + scale (cond - uncond)`, the mix of a model's two predictions. `from_cond` writes it from the other side,
    `cond + (scale - 1)(cond - uncond)`: the same but for the rounding, so a model takes the form of its release. `less` is taken off the
    difference first."""
    diff = cond - uncond
    if less is not None:
        diff = diff - less
    return cond + diff * (scale - 1.0) if from_cond else uncond + diff * scale
