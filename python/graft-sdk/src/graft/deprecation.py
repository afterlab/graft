"""The notice for a name that has a better one. A deprecated name keeps working in all of 0.1.x."""

from __future__ import annotations

import logging
import sys

log = logging.getLogger("graft.sdk")
_TOLD: set[tuple[str, str]] = set()


def deprecated(old: str, new: str) -> None:
    """Call this first in a function that is kept under an old name: logs, once per plugin that uses it, that `old` is
    deprecated and `new` is the name to use."""
    frame = sys._getframe(1)
    skip = {"graft", "graft_worker", _package(frame)}
    while frame is not None and _package(frame) in skip:
        frame = frame.f_back
    plugin = _package(frame) if frame is not None else ""
    if (plugin, old) in _TOLD:
        return
    _TOLD.add((plugin, old))
    log.warning("%s uses %s, which is deprecated: use %s", plugin or "a plugin", old, new)


def _package(frame) -> str:
    return str(frame.f_globals.get("__name__", "")).partition(".")[0]
