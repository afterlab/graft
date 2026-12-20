"""One model the manager holds."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(eq=False)
class Entry:
    """Satisfies `graft.context.ModelEntry` (key, label, tier, bytes, module). `module` is None in the
    `mmap` tier: the CPU copy was dropped and `loader` rebuilds it from the memory-mapped file."""

    key: str
    label: str
    bytes: int
    module: Any
    arch: str | None = None
    tier: str = "cpu"  # gpu | cpu | mmap
    pins: int = 0
    last_used: float = field(default_factory=time.monotonic)
    loader: Callable[[], Any] | None = None
    # Per-entry override of the memory mode: whole (move the whole module on use), sequential (group
    # offload hooks), none (the manager only keeps it pinned and loaded; the node places it).
    policy: str | None = None
    hooks: Any = None  # the installed group-offload handle, if any
    residency: str = "auto"  # auto | keep_loaded | unload_after_use (graft.memory)
    assistant: bool = False  # last used by a `call`, not by a node

    def touch(self) -> None:
        self.last_used = time.monotonic()
