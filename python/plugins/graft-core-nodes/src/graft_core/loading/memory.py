"""Per-model memory overrides for nodes that run a model (python-sdk.md section 4).

A model descriptor may carry `memory_mode` (`gpu | model_offload | sequential_offload`; `auto` or absent follows the
worker's setting) and `budget_gb` (the accelerator bytes its entry may hold: a larger model streams with partial
residency inside it). A text-encoder descriptor carries `device` (`auto | gpu | stream | cpu`) and optionally
`free_after_encode` (`auto | true | false`); the manager reads both (`ModelManager._configure`). The mode override
lasts for one use of the model: the manager's task mode is switched for the call and put back after it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any

import torch

OVERRIDES = ("gpu", "model_offload", "sequential_offload")
ENCODER_DEVICES = ("auto", "gpu", "stream", "cpu")


def resolve_mode(ctx: Any, descriptor: dict[str, Any]) -> str | None:
    """The memory mode a model runs under: its own `memory_mode` override, else None (the worker's mode). NF4
    weights cannot be streamed (their quantisation state stays behind on the host), so sequential
    offload, whether asked by the model or by the worker, becomes model offload for them."""
    mode = descriptor.get("memory_mode")
    if descriptor.get("quantize") == "nf4":
        effective = mode if mode in OVERRIDES else getattr(ctx, "memory_mode", "auto")
        if effective == "sequential_offload":
            ctx.log.info("%s holds NF4 weights, which streaming cannot move: using model_offload instead", descriptor.get("name", "model"))
            return "model_offload"
    return mode


def release_pinned_memory() -> None:
    """Hand the host's cached pinned allocations back to the system."""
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


def call_workspace(ctx: Any, entries: Any, activation: int) -> int:
    """What a network call plans for beside its models (`use(workspace=)`): nothing while the models and the call's
    `activation` estimate (bytes) fit the free memory together, so they are placed whole; else the estimate, so auto mode
    streams the model with that much kept free instead of running out of memory. The manager's reserve counts towards
    the estimate here: a model that just fits is not streamed."""
    backend = getattr(ctx.models, "backend", None)
    capacity = backend.capacity() if backend is not None else None
    if activation <= 0 or capacity is None or not hasattr(ctx.models, "fits"):
        return 0
    margin = 512 << 20
    beside = activation + margin - max(margin, capacity // 10)
    return 0 if ctx.models.fits(beside, *entries) else int(activation)


def streamed_when_tight(ctx: Any, descriptor: dict[str, Any], mode: str | None, workspace: int) -> AbstractContextManager[None]:
    """Auto mode for a network whose call takes the whole card by itself (`workspace`, from `call_workspace`): the network streams. The
    manager places a model whole beside a workspace no mode can give, which is right for a VAE that then works in tiles."""
    auto = mode not in OVERRIDES and getattr(ctx, "memory_mode", "auto") == "auto" and descriptor.get("quantize") != "nf4"
    return memory_override(ctx, "sequential_offload" if auto and workspace and not ctx.models.fits(workspace) else None)


def encoder_device(ctx: Any, descriptor: dict[str, Any]) -> torch.device | None:
    """`cpu` when the encoder descriptor asks for it, else None: the manager places the encoder like any model. In
    `auto` it runs whole on the accelerator when it fits the memory free now (other programs' share counted), else it
    streams with as many blocks resident as fit (it no longer falls back to the CPU because it is large); `stream`
    always streams, `gpu` places it whole."""
    want = descriptor.get("device", "auto")
    if want == "cpu":
        return torch.device("cpu")
    if want == "auto" and hasattr(ctx.models, "fits"):
        size = int(descriptor.get("bytes") or 0)
        if size and not ctx.models.fits(size):
            ctx.log.info("%s (%d MB) streams on the accelerator: it does not fit the memory free now", descriptor.get("name", "text encoder"), size // 1_000_000)
    return None
