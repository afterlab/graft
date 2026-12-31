"""What changes for a node while it runs (`ctx.live`): the reader thread puts it in, the node reads it."""

from __future__ import annotations

import logging
import threading
from types import MappingProxyType
from typing import Any, Callable

import graft as g

from graft_worker import _protocol as p

FEATURE = "live"  # in `hello.features`: this worker takes `live` messages
_log = logging.getLogger(__name__)


class LiveInputs:
    """One per task. The host has checked the values; one that still does not decode leaves the value before it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._read: dict[str, Callable[[p.ValueDesc], Any]] = {}
        self._new: dict[str, p.ValueDesc] = {}
        self._now = g.Live(values=MappingProxyType({}))

    def begin(self, values: dict[str, Any], read: dict[str, Callable[[p.ValueDesc], Any]]) -> None:
        """The node starts with `values`; `read` decodes a new value of each."""
        with self._lock:
            self._read = read
            self._now = g.Live(MappingProxyType(dict(values)), self._now.position, self._now.playing, self._now.finish)

    def put(self, msg: p.Live) -> None:
        with self._lock:
            self._new.update(msg.values)
            now, heard = self._now, msg.playback
            self._now = g.Live(now.values, heard.position_s if heard else now.position, heard.playing if heard else now.playing,
                               now.finish or msg.finish)

    def now(self) -> g.Live:
        with self._lock:
            if self._new:
                values = dict(self._now.values)
                for name, desc in self._new.items():
                    try:
                        values[name] = self._read[name](desc)
                    except Exception as e:  # noqa: BLE001 - a change that cannot be read must not end the take
                        _log.warning("the new value of %s was not taken: %s", name, e)
                self._new = {}
                self._now = g.Live(MappingProxyType(values), self._now.position, self._now.playing, self._now.finish)
            return self._now
