"""Model loaders: how a model descriptor becomes a module again.

`@g.model_loader("myplugin.checkpoint")` registers `fn(descriptor: dict) -> module`. A descriptor whose
`"loader"` names it (plus `"key"`, `"arch"`, and optionally `"name"` and `"bytes"`) can be rebuilt by any worker
of the environment: after a worker restart, for `prefetch`, or when the model manager dropped the module to
its `mmap` tier. The function should load weights memory-mapped (safetensors `safe_open`, `torch.load(...,
mmap=True)`) so a rebuild is cheap. It runs on the worker's executor or prefetch thread, never on the host.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from graft.errors import Unsupported

NAME = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$")

_LOADERS: dict[str, Callable[[dict[str, Any]], Any]] = {}


def model_loader(name: str) -> Callable[[Callable[[dict[str, Any]], Any]], Callable[[dict[str, Any]], Any]]:
    """Register a loader under a dotted lowercase id namespaced by plugin."""

    def wrap(fn: Callable[[dict[str, Any]], Any]) -> Callable[[dict[str, Any]], Any]:
        if not NAME.match(name):
            raise ValueError(f"loader name {name!r} must be dotted lowercase, e.g. 'myplugin.checkpoint'")
        known = _LOADERS.get(name)
        if known is not None and (known.__module__, known.__qualname__) != (fn.__module__, fn.__qualname__):
            raise ValueError(f"loader {name!r} is registered by both {known.__module__}.{known.__qualname__} and {fn.__module__}.{fn.__qualname__}, and the first one keeps it")
        _LOADERS[name] = fn
        return fn

    return wrap


def lookup(name: str) -> Callable[[dict[str, Any]], Any]:
    """The function registered under `name` with `@graft.model_loader`."""
    try:
        return _LOADERS[name]
    except KeyError:
        raise Unsupported(f"model loader {name!r} is not registered (is its plugin loaded?)") from None


def loaders() -> dict[str, Callable[[dict[str, Any]], Any]]:
    return dict(_LOADERS)
