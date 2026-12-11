"""Model manager. This is the bookkeeping core: entries by key with pinning and LRU order, residency
reported as `model_state`. Moving weights between tiers, memory modes and the group-offload hook
arrive with the transfer and model-manager package; the surface below is the contract's, so nodes
written against it keep working."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import leaxer as lx

from leaxer_worker import _protocol as p
from leaxer_worker import system


@dataclass
class Entry:
    key: str
    label: str
    bytes: int
    module: Any
    arch: str | None = None
    tier: str = "cpu"
    pins: int = 0
    last_used: float = field(default_factory=time.monotonic)

    def touch(self) -> None:
        self.last_used = time.monotonic()


class ModelManager:
    def __init__(self, torch: Any = None, device_index: int = 0) -> None:
        self._entries: dict[str, Entry] = {}
        self._torch = torch
        self._device_index = device_index
        self._started = time.monotonic()
        self.on_change: Callable[[], None] = lambda: None

    def get(self, key: str, *, load: Callable[[], Any], bytes_hint: int | None = None, label: str = "",
            arch: str | None = None, offload: str | None = None) -> Entry:
        entry = self._entries.get(key)
        if entry is None:
            module = load()
            entry = Entry(key=key, label=label or key, bytes=int(bytes_hint or 0), module=module, arch=arch)
            self._entries[key] = entry
            self.on_change()
        entry.touch()
        return entry

    def materialize(self, handle: lx.ModelHandle) -> Entry:
        entry = self._entries.get(handle.key)
        if entry is None:
            raise lx.Unsupported(f"rebuilding {handle.key} from its descriptor needs the model loaders of the node pack")
        entry.touch()
        return entry

    @contextmanager
    def use(self, *entries: Entry, device: Any = None) -> Iterator[None]:
        for e in entries:
            e.pins += 1
            e.touch()
        try:
            yield
        finally:
            for e in entries:
                e.pins -= 1

    def offload(self, key: str, tier: str) -> None:
        entry = self._entries.get(key)
        if entry is not None and entry.pins == 0 and entry.tier != tier:
            entry.tier = tier
            self.on_change()

    def unload(self, key: str) -> None:
        if self._entries.pop(key, None) is not None:
            self.on_change()

    def unload_all(self) -> None:
        self._entries.clear()
        self.on_change()

    def trim(self, target_free: int) -> None:
        pass  # tier moves arrive with the model-manager package

    def state(self) -> p.ModelState:
        now = time.monotonic()
        entries = [
            p.ModelEntryState(key=e.key, label=e.label, arch=e.arch, bytes=e.bytes, tier=e.tier, pinned=e.pins > 0,
                              last_used_ms=int((now - e.last_used) * 1000))
            for e in sorted(self._entries.values(), key=lambda e: e.last_used)
        ]
        return p.ModelState(entries=entries, vram=system.vram_info(self._torch, self._device_index), ram=system.ram_info())
