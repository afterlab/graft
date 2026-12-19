"""Build modules on the meta device and assign real tensors, with a strict load report.

Building on the meta device costs no memory and no random initialisation. `assign_weights` then puts
the file's tensors in place with `load_state_dict(assign=True)`, so per-tensor dtypes chosen by the
caller are kept (essential for fp8 storage). Every missing or unexpected key is an error unless the
caller allowed it by prefix, so a wrong conversion fails loudly instead of leaving random weights.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TypeVar

import graft as g
import torch
from torch import nn

M = TypeVar("M", bound=nn.Module)


class LoadError(g.ModelLoadError, RuntimeError):
    """A state dict did not fit the module it was assigned to."""


@dataclass
class LoadReport:
    loaded: int = 0
    left_on_meta: list[str] = field(default_factory=list)
    ignored: list[str] = field(default_factory=list)


def _install() -> threading.local:
    """Teach `nn.Module` once to register parameters on the meta device on the threads that ask for it.

    accelerate's `init_empty_weights` swaps the method for the whole process while it is open. The worker reads the next
    model on a second thread while a node runs: two such blocks that overlap would leave the swap in place for good, and
    every module built afterwards would have no weights."""
    register = nn.Module.register_parameter
    if hasattr(register, "graft_empty"):
        return register.graft_empty
    state = threading.local()

    def register_parameter(module: nn.Module, name: str, param: nn.Parameter | None) -> None:
        register(module, name, param)
        if param is not None and getattr(state, "depth", 0):
            kept = module._parameters[name]
            module._parameters[name] = type(kept)(kept.to("meta"), **{**kept.__dict__, "requires_grad": param.requires_grad})

    register_parameter.graft_empty = state
    nn.Module.register_parameter = register_parameter
    return state


_EMPTY = _install()


@contextmanager
def empty_parameters() -> Iterator[None]:
    """Modules built in this block, on this thread, get their parameters on the meta device (buffers stay real)."""
    _EMPTY.depth = getattr(_EMPTY, "depth", 0) + 1
    try:
        yield
    finally:
        _EMPTY.depth -= 1


def empty_module(factory: Callable[[], M]) -> M:
    """Run `factory` with parameters created on the meta device (buffers stay real)."""
    with empty_parameters():
        return factory()


def assign_weights(
    module: nn.Module,
    state: Mapping[str, torch.Tensor],
    *,
    device: str | torch.device,
    dtype: torch.dtype | None = None,
    allow_missing: Iterable[str] = (),
    ignore_unexpected: Iterable[str] = (),
) -> LoadReport:
    """Assign `state` to `module` (cast floating tensors to `dtype`, move everything to `device`).

    `allow_missing` / `ignore_unexpected` are key prefixes; parameters under an allowed missing
    prefix stay on the meta device (for example the encoder of a decoder-only VAE).
    """
    allow_missing = tuple(allow_missing)
    ignore_unexpected = tuple(ignore_unexpected)
    expected = set(module.state_dict(keep_vars=True).keys())
    provided = set(state.keys())
    missing = sorted(expected - provided)
    unexpected = sorted(provided - expected)
    bad_missing = [k for k in missing if not k.startswith(allow_missing)] if allow_missing else missing
    bad_unexpected = [k for k in unexpected if not k.startswith(ignore_unexpected)] if ignore_unexpected else unexpected
    if bad_missing or bad_unexpected:
        raise LoadError(_describe(type(module).__name__, bad_missing, bad_unexpected))

    report = LoadReport(left_on_meta=missing, ignored=unexpected)
    casted = {}
    for key in expected & provided:
        tensor = state[key]
        target = dtype if (dtype is not None and tensor.is_floating_point()) else tensor.dtype
        casted[key] = tensor.to(device=device, dtype=target)
    module.load_state_dict(casted, strict=False, assign=True)
    report.loaded = len(casted)
    _move_real_buffers(module, device)
    return report


def _move_real_buffers(module: nn.Module, device: str | torch.device) -> None:
    """Move buffers created outside the meta context (non-persistent ones such as position ids)."""
    for sub in module.modules():
        for name, buf in list(sub._buffers.items()):
            if buf is not None and not buf.is_meta and buf.device != torch.device(device):
                sub._buffers[name] = buf.to(device)


def _describe(name: str, missing: list[str], unexpected: list[str]) -> str:
    lines = [f"{name}: state dict does not match ({len(missing)} missing, {len(unexpected)} unexpected)"]
    lines += [f"  missing    {k}" for k in missing[:40]]
    lines += [f"  unexpected {k}" for k in unexpected[:40]]
    if len(missing) > 40 or len(unexpected) > 40:
        lines.append("  ...")
    return "\n".join(lines)
