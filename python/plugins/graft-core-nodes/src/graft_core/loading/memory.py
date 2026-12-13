"""Per-model memory overrides for nodes that run a model (python-sdk.md section 4).

A model descriptor may carry `memory_mode` (`gpu | model_offload | sequential_offload`; `auto` or absent follows the
worker's setting) and a text-encoder descriptor `device` (`auto | gpu | cpu`). The override lasts for one use of the
model: the manager's task mode is switched for the call and put back after it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch

OVERRIDES = ("gpu", "model_offload", "sequential_offload")
AUTO_CPU_SHARE = 0.5  # `device = auto`: encoders larger than this share of the card's capacity run on the CPU


def resolve_mode(ctx: Any, descriptor: dict[str, Any]) -> str | None:
    """The memory mode a model runs under: its own `memory_mode` override, else None (the worker's mode). NF4
    weights cannot be group-offloaded (their quantisation state stays behind on the host), so sequential
    offload, whether asked by the model or by the worker, becomes model offload for them."""
    mode = descriptor.get("memory_mode")
    if descriptor.get("quantize") == "nf4":
        effective = mode if mode in OVERRIDES else getattr(ctx, "memory_mode", "auto")
        if effective == "sequential_offload":
            ctx.log.info("%s holds NF4 weights, which group offloading cannot move: using model_offload instead", descriptor.get("name", "model"))
            return "model_offload"
    return mode


def release_pinned_memory() -> None:
    """Hand the host's cached pinned allocations back (group offloading with streams pins a copy of the model)."""
    if hasattr(torch._C, "_host_emptyCache"):
        torch._C._host_emptyCache()


@contextmanager
def memory_override(ctx: Any, mode: str | None) -> Iterator[None]:
    """Run the body under `mode` as the manager's memory mode; `auto` / None leaves the worker's mode alone."""
    if mode not in OVERRIDES:
        yield
        return
    escalate = bool(getattr(ctx, "oom_retry", False))
    ctx.models.begin_task(mode, escalate=escalate)
    try:
        yield
    finally:
        ctx.models.begin_task(getattr(ctx, "memory_mode", "auto"), escalate=escalate)
        if mode == "sequential_offload":
            release_pinned_memory()


def make_room(ctx: Any, entry: Any, mode: str | None, device: Any = None, *, joined: Any = ()) -> None:
    """Before a model is placed whole on the accelerator, offload idle models until it fits with headroom for
    activations (a tenth of the card, at least 512 MiB). Skipped on the CPU, for models that run in sequential
    offload, and for models that cannot fit the card whole anyway. `joined`: entries placed in the same use (counted
    when they are not on the accelerator yet)."""
    mode = mode if mode in OVERRIDES else getattr(ctx, "memory_mode", "auto")
    backend = getattr(ctx.models, "backend", None)
    capacity = backend.capacity() if backend is not None else None
    placing = [e for e in (entry, *joined) if e.tier != "gpu"]
    if capacity is None or not placing or mode == "sequential_offload" or getattr(device, "type", device) == "cpu":
        return
    need = sum(int(e.bytes) for e in placing) + max(512 << 20, capacity // 10)
    if need <= capacity:
        ctx.models.trim(need)


def encoder_device(ctx: Any, descriptor: dict[str, Any]) -> torch.device | None:
    """`cpu` when the encoder descriptor asks for it, or for `auto` when its weights are too big for the card or
    do not fit the accelerator memory free now (another program may hold part of the card), else None: the
    manager places it like any model."""
    want = descriptor.get("device", "auto")
    if want == "cpu":
        return torch.device("cpu")
    if want != "auto":
        return None
    capacity = ctx.models.backend.capacity() if hasattr(ctx.models, "backend") else None
    size = int(descriptor.get("bytes") or 0)
    if capacity is not None and (size > AUTO_CPU_SHARE * capacity or not ctx.models.fits(size)):
        ctx.log.info("%s (%d MB) runs on the CPU: it does not fit the accelerator memory free now", descriptor.get("name", "text encoder"), size // 1_000_000)
        return torch.device("cpu")
    return None
