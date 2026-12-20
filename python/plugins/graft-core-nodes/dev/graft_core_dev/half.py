"""Half precision on any processor: without AVX-512 PyTorch computes bf16 and fp16 on the CPU up to 25 times slower, and a runner of the CI may
have it or not. A test that compares runs with each other, not with fixed numbers, computes these calls in fp32 and rounds the result."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

HALF = (torch.bfloat16, torch.float16)
CALLS = ("linear", "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d", "scaled_dot_product_attention")


def _in_full(call: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    @functools.wraps(call)
    def run(first: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if first.dtype not in HALF:
            return call(first, *args, **kwargs)
        full = [a.float() if isinstance(a, torch.Tensor) and a.dtype in HALF else a for a in (first, *args)]
        named = {k: v.float() if isinstance(v, torch.Tensor) and v.dtype in HALF else v for k, v in kwargs.items()}
        return call(*full, **named).to(first.dtype)

    return run


def compute_in_full() -> None:
    """For the rest of the process."""
    for name in CALLS:
        setattr(F, name, _in_full(getattr(F, name)))
