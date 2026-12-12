"""Python logging → `log` frames. Node code logs through `ctx.log` (logger `leaxer.node`)."""

from __future__ import annotations

import logging
from typing import Callable

from leaxer_worker import _protocol as p

_LEVELS = {"CRITICAL": "error", "ERROR": "error", "WARNING": "warn", "INFO": "info", "DEBUG": "debug"}


class FrameLogHandler(logging.Handler):
    def __init__(self, send: Callable[[p.WorkerMsg], None], current_task: Callable[[], int | None]) -> None:
        super().__init__()
        self._send = send
        self._current_task = current_task

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._send(p.LogLine(level=_LEVELS.get(record.levelname, "info"), message=record.getMessage()[:4000],
                                 task=self._current_task(), logger=record.name))
        except Exception:
            pass  # a log line must never take a task down


def install(send: Callable[[p.WorkerMsg], None], current_task: Callable[[], int | None], level: str) -> None:
    root = logging.getLogger("leaxer")
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(FrameLogHandler(send, current_task))
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.propagate = False
