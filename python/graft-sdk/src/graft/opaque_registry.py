"""Opaque plugin values and the only way they cross a process boundary.

`@opaque("graft.detect.detections")` registers a class. The class provides:

    def to_bundle(self) -> tuple[dict[str, Tensor], dict]          # tensors by name, JSON metadata
    @classmethod
    def from_bundle(cls, tensors: dict[str, Tensor], meta: dict)   # inverse

The worker ships the tensors in a shared-memory bundle and the metadata as JSON next to it. There is
no pickle anywhere: a value that cannot be expressed as named tensors plus JSON cannot be opaque.
This module is torch-free; "tensor" means any object with `shape` and `dtype`.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, NamedTuple

KIND_PATTERN = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$")

_REGISTRY: dict[str, type] = {}


class Bundle(NamedTuple):
    kind: str
    tensors: dict[str, Any]
    meta: dict[str, Any]


def _same_class(a: type, b: type) -> bool:
    return (a.__module__, a.__qualname__) == (b.__module__, b.__qualname__)


def opaque(kind: str) -> Callable[[type], type]:
    """Register a class as the `Opaque<kind>` value. `kind` is a dotted lowercase id, namespaced by plugin."""

    def wrap(cls: type) -> type:
        if not KIND_PATTERN.match(kind):
            raise ValueError(f"opaque kind {kind!r} must be dotted lowercase, e.g. 'myplugin.thing'")
        if not callable(getattr(cls, "to_bundle", None)):
            raise TypeError(f"{cls.__qualname__}: an opaque class needs a to_bundle() method")
        if not callable(getattr(cls, "from_bundle", None)):
            raise TypeError(f"{cls.__qualname__}: an opaque class needs a from_bundle(tensors, meta) classmethod")
        known = _REGISTRY.get(kind)
        if known is not None and not _same_class(known, cls):
            raise ValueError(f"opaque kind {kind!r} is registered by both {known.__module__}.{known.__qualname__} and {cls.__module__}.{cls.__qualname__}, and the first one keeps it")
        _REGISTRY[kind] = cls
        cls.__graft_opaque__ = kind  # type: ignore[attr-defined]
        return cls

    return wrap


def opaque_classes() -> dict[str, type]:
    """Every registered kind and its class (a copy)."""
    return dict(_REGISTRY)


def lookup(kind: str) -> type:
    try:
        return _REGISTRY[kind]
    except KeyError:
        raise LookupError(f"opaque kind {kind!r} is not registered (is its plugin loaded?)") from None


def kind_of(value: Any) -> str | None:
    """The registered kind of `value`, or None."""
    kind = getattr(type(value), "__graft_opaque__", None)
    return kind if kind in _REGISTRY else None


def check_bundle(tensors: Any, meta: Any) -> None:
    if not isinstance(tensors, dict):
        raise TypeError("a bundle's tensors must be a dict[str, Tensor]")
    for name, t in tensors.items():
        if not isinstance(name, str) or not name:
            raise TypeError(f"bundle tensor names must be non-empty strings, got {name!r}")
        if not (hasattr(t, "shape") and hasattr(t, "dtype")):
            raise TypeError(f"bundle entry {name!r} is a {type(t).__name__}, not a tensor (no pickle, no objects)")
    if not isinstance(meta, dict):
        raise TypeError("a bundle's meta must be a dict of JSON data")
    try:
        json.dumps(meta, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise TypeError(f"a bundle's meta must be plain JSON data: {e}") from None


def to_bundle(value: Any) -> Bundle:
    """Split a registered opaque value into named tensors + JSON metadata."""
    kind = kind_of(value)
    if kind is None:
        raise TypeError(f"{type(value).__name__} is not a registered opaque class")
    tensors, meta = value.to_bundle()
    check_bundle(tensors, meta)
    return Bundle(kind, dict(tensors), dict(meta))


def from_bundle(kind: str, tensors: dict[str, Any], meta: dict[str, Any]) -> Any:
    """Rebuild a value of `kind` from its bundle."""
    check_bundle(tensors, meta)
    return lookup(kind).from_bundle(tensors, meta)  # type: ignore[attr-defined]
