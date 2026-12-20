"""Half precision on any processor: without AVX-512 PyTorch computes bf16 and fp16 on the CPU up to 25 times slower, and a runner of the CI may
have it or not. A test that compares runs with each other, not with fixed numbers, computes these calls in fp32 and rounds the result;
a test of bf16 itself runs inside `in_half()`."""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Callable, Iterator
from typing import Any

import torch
import torch.nn.functional as F

HALF = (torch.bfloat16, torch.float16)
CALLS = ("linear", "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d", "scaled_dot_product_attention")
_REAL: dict[str, Callable[..., torch.Tensor]] = {}  # the calls as PyTorch has them, while they are replaced


def _in_full(call: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    @functools.wraps(call)
    def run(*args: Any, **kwargs: Any) -> torch.Tensor:
        first = next((a for a in (*args, *kwargs.values()) if isinstance(a, torch.Tensor)), None)  # the input, however it is passed
        if first is None or first.dtype not in HALF:
            return call(*args, **kwargs)
        full = [a.float() if isinstance(a, torch.Tensor) and a.dtype in HALF else a for a in args]
        named = {k: v.float() if isinstance(v, torch.Tensor) and v.dtype in HALF else v for k, v in kwargs.items()}
        return call(*full, **named).to(first.dtype)

    return run


def compute_in_full() -> None:
    """For the rest of the process (or until `in_half` says otherwise)."""
    if _REAL:
        return
    for name in CALLS:
        _REAL[name] = getattr(F, name)
        setattr(F, name, _in_full(_REAL[name]))


@contextlib.contextmanager
def in_half() -> Iterator[None]:
    """The calls compute in bf16 and fp16 as PyTorch does, for a test of these types themselves."""
    wrapped = {name: getattr(F, name) for name in _REAL}
    for name, call in _REAL.items():
        setattr(F, name, call)
    try:
        yield
    finally:
        for name, call in wrapped.items():
            setattr(F, name, call)
