"""Model residency (how long a loaded model stays in the worker) and where a placed model runs (`module_device`).

Every loader declares the residency the same way:

    @g.node(..., inputs=[..., g.residency_input()])
    def load(ctx, file, residency="auto"):
        descriptor = g.with_residency({...}, residency)
        ctx.models.get(key, load=..., residency=residency)

- `auto`: the model manager places and evicts the model as it sees fit (the default).
- `keep_loaded`: stays loaded across runs. It is never dropped from the worker, Free VRAM skips it, it leaves the
  accelerator only when a call cannot fit otherwise, and its worker skips the idle shutdown. Unload model and
  Unload All Models still drop it.
- `unload_after_use`: the engine unloads it once the last node of the run that uses it has finished.

The descriptor carries the choice, so a worker that rebuilds the model from its descriptor (after a restart, or
for a downstream node of a cached run) applies it too.
"""

from __future__ import annotations

import sys
import threading
import weakref
from dataclasses import dataclass
from typing import Any, Callable

from graft.decl import In

RESIDENCY = ("auto", "keep_loaded", "unload_after_use")
PORT = "residency"


_NO_MEMORY = ("out of memory", "ALLOC_FAILED", "can't allocate memory")  # CUDA's runtime, its libraries, torch on the CPU


def is_out_of_memory(exc: BaseException | None) -> bool:
    """Whether `exc` says the card or the host ran out of memory.

    Not only torch's own class: the CUDA runtime and its libraries raise a plain RuntimeError, and torch.compile wraps what a
    compiled block raised in an error of its own. Code that catches a wide error and then does without an ability (a backend, a
    kernel, compilation) asks this first and raises it on: the memory manager frees room and the call runs again."""
    while isinstance(exc, (MemoryError, RuntimeError)):
        if isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError" or any(t in str(exc) for t in _NO_MEMORY):
            return True
        exc = exc.__cause__
    return False


def residency_input(default: str = "auto") -> In:
    """The `residency` input of a loader node: auto | keep_loaded | unload_after_use."""
    if default not in RESIDENCY:
        raise ValueError(f"residency must be one of {', '.join(RESIDENCY)}, got {default!r}")
    return In(PORT, "String", default=default, choices=list(RESIDENCY), label="Residency", advanced=True,
              description="auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). "
                          "unload_after_use: unloaded once the last node of the run that uses it has finished.")


def residency_of(value: Any) -> str:
    """A residency value from an input or a descriptor (`None` and `""` are `auto`; spaces read as `_`)."""
    if value is None or value == "":
        return "auto"
    name = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    if name not in RESIDENCY:
        raise ValueError(f"residency must be one of {', '.join(RESIDENCY)}, got {value!r}")
    return name


def with_residency(descriptor: dict[str, Any], residency: Any) -> dict[str, Any]:
    """The descriptor with its residency set (left out for `auto`, so existing descriptors and keys stay as they are)."""
    out = {k: v for k, v in descriptor.items() if k != PORT}
    name = residency_of(residency)
    if name != "auto":
        out[PORT] = name
    return out


@dataclass(frozen=True)
class HeldCache:
    key: str
    label: str
    size: Callable[[], int]
    release: Callable[[], None]
    package: str = ""  # whose cache it is


_HELD: dict[str, HeldCache] = {}
_HELD_LOCK = threading.Lock()


def hold_cache(key: str, label: str, size: Callable[[], int], release: Callable[[], None]) -> None:
    """Declare host memory a plugin keeps between calls outside any model (parsed files and the like).

    `size()` is the bytes held now; `release()` drops all of it (the next call rebuilds what it needs). The worker lists
    the cache with its models while it holds anything, so the memory card counts it, and releases it on Unload All Models,
    Unload model for its key and Free VRAM. `key` starts with your plugin's or your package's name. Registering a key again
    replaces it; a key of another plugin is refused."""
    package = str(sys._getframe(1).f_globals.get("__name__", "")).partition(".")[0]
    with _HELD_LOCK:
        known = _HELD.get(key)
        if known is not None and known.package != package:
            raise ValueError(f"the cache {key!r} is held by both {known.package} and {package}, and the first one keeps the name")
        _HELD[key] = HeldCache(key, label, size, release, package)


def held_caches() -> list[HeldCache]:
    """The worker's: every cache plugins declared with `hold_cache`."""
    with _HELD_LOCK:
        return list(_HELD.values())


# module -> the device it computes on, for every module under a streamed model (the worker's streamer keeps it)
_STREAMED: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()


def mark_streamed(module: Any, device: Any) -> None:
    """The worker's: `module` and everything under it is streamed to `device` from now on (None: no longer streamed)."""
    for m in module.modules():
        if device is None:
            _STREAMED.pop(m, None)
        else:
            _STREAMED[m] = device


def is_streamed(module: Any) -> bool:
    """Whether the weights of `module` come to the accelerator a block at a time and have no fixed place there."""
    return module in _STREAMED


def module_device(module: Any) -> Any:
    """The `torch.device` a placed model (or a part of one) computes on: where its inputs go.

    Do not ask a parameter for it. Between calls the blocks of a streamed model are on the CPU, with little free memory all
    of them, while the model runs on the accelerator. A model that is not streamed runs on the accelerator when any of its
    tensors is there (a table kept in host RAM does not count), else on the CPU; tensors on the meta device are skipped."""
    device = _STREAMED.get(module)
    if device is not None:
        return device
    for tensors in (module.parameters(), module.buffers()):
        for t in tensors:
            if t.device.type not in ("cpu", "meta"):
                return t.device
    import torch

    return torch.device("cpu")
