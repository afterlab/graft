"""The model manager (`ctx.models`): entries by key, three tiers, LRU, pinning, memory modes, OOM capture.

Tiers: `gpu` (on the accelerator), `cpu` (in RAM), `mmap` (the RAM copy dropped; `loader` rebuilds it from
the memory-mapped weight file, which the OS page cache keeps cheap). Moves are logged on the
`leaxer.models` logger with their reason. Eviction takes the least recently used *unpinned* entry; a model
pinned by `use()` is never moved, whatever the pressure. `ram_budget_bytes` caps the `cpu` tier (excess goes
to `mmap`), `vram_budget_bytes` caps the accelerator (it emulates a smaller card). Public methods may be
called from the executor thread and from the prefetch thread; `on_change` runs after the lock is released.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator

import leaxer as lx
from leaxer import loaders

from leaxer_worker import _protocol as p
from leaxer_worker import system
from leaxer_worker.models import modes, offload
from leaxer_worker.models.backend import Backend, TorchBackend
from leaxer_worker.models.entry import Entry

log = logging.getLogger("leaxer.models")
_MIB = 1 << 20


class ModelOutOfMemory(MemoryError):
    """The models of a call do not fit even after offloading everything unpinned."""


def module_nbytes(module: Any) -> int:
    """Parameter and buffer bytes of a torch module; 0 for anything else."""
    if not (hasattr(module, "parameters") and hasattr(module, "buffers")):
        return 0
    return sum(t.numel() * t.element_size() for t in [*module.parameters(), *module.buffers()])


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError"


class ModelManager:
    def __init__(self, torch: Any = None, device_index: int = 0, *, vram_budget_bytes: int | None = None,
                 ram_budget_bytes: int | None = None, backend: Backend | None = None) -> None:
        self._entries: dict[str, Entry] = {}
        self._torch = torch
        self.backend: Backend = backend or TorchBackend(torch, device_index, vram_budget_bytes)
        self.ram_budget = ram_budget_bytes
        self._lock = threading.RLock()
        self._key_locks: dict[str, threading.Lock] = {}
        self._dirty = False
        self._mode, self._escalate = "auto", False
        self.on_change: Callable[[], None] = lambda: None
        # The group-offload hook: (torch, module, onload device, offload device, blocks per group) -> handle.
        self.group_offload_hook: Callable[..., Any] = offload.install

    # -- bookkeeping --

    def begin_task(self, mode: str, *, escalate: bool = False) -> None:
        """The memory mode of the task about to run (`auto | gpu | model_offload | sequential_offload`)."""
        self._mode, self._escalate = (mode if mode in modes.MODES else "auto"), escalate

    def _notify(self) -> None:
        if self._dirty:
            self._dirty = False
            self.on_change()

    def _lru(self, keep: Callable[[Entry], bool]) -> Entry | None:
        pool = [e for e in self._entries.values() if e.pins == 0 and keep(e)]
        return min(pool, key=lambda e: e.last_used, default=None)

    def _gpu_used(self) -> int:
        return sum(e.bytes for e in self._entries.values() if e.tier == "gpu")

    def _ram_used(self) -> int:
        return sum(e.bytes for e in self._entries.values() if e.tier == "cpu")

    # -- tier moves --

    def _move(self, e: Entry, tier: str, reason: str) -> None:
        src = e.tier
        if src == tier:
            return
        if tier == "mmap":
            if e.loader is None:
                raise lx.Unsupported(f"{e.label} cannot be dropped to the mmap tier: it has no loader")
            self._detach(e)
            e.module = None
        else:
            self._detach(e)  # hooks never survive a tier change
            if e.module is None:  # mmap -> cpu/gpu, or a module dropped because its hooks could not come off
                self._reload(e)
            if tier == "gpu":
                self.backend.to_device(e.module)
            elif src == "gpu":
                self.backend.to_host(e.module)
        e.tier = tier
        self._dirty = True
        log.info("moved %s %s -> %s (%d MiB): %s", e.label, src, tier, e.bytes // _MIB, reason)
        if tier != "gpu" and src == "gpu":
            gc.collect()
            self.backend.release_cache()

    def _reload(self, e: Entry) -> None:
        """mmap -> cpu: rebuild the module from its loader (the weight file's pages are in the page cache)."""
        t0 = time.monotonic()
        e.module = e.loader()  # type: ignore[misc] - entries without a loader never reach the mmap tier
        e.tier = "cpu"
        self._dirty = True
        log.info("reloaded %s mmap -> cpu (%d MiB) in %d ms", e.label, e.bytes // _MIB, (time.monotonic() - t0) * 1000)

    def _detach(self, e: Entry) -> None:
        """Take group-offload hooks off an entry; hooks that cannot be removed cost the module (rebuilt on use)."""
        if e.hooks is None:
            return
        if not e.hooks.remove():
            if e.loader is None:
                raise lx.Unsupported(f"{e.label} was group-offloaded by diffusers and cannot be moved without a loader")
            e.module = None
            e.tier = "mmap"
        log.info("removed group offloading from %s", e.label)
        e.hooks = None

    def _enforce_ram(self, extra: int = 0, keep: Entry | None = None) -> None:
        if not self.ram_budget:
            return
        while self._ram_used() + extra > self.ram_budget:
            victim = self._lru(lambda e: e.tier == "cpu" and e.loader is not None and e is not keep)
            if victim is None:
                log.warning("RAM budget of %d MiB exceeded by %d MiB: every cpu-tier model is pinned or cannot be reloaded",
                            self.ram_budget // _MIB, (self._ram_used() + extra - self.ram_budget) // _MIB)
                return
            self._move(victim, "mmap", f"RAM budget of {self.ram_budget // _MIB} MiB exceeded")

    def _make_room(self, need: int, for_label: str) -> None:
        cap = self.backend.capacity()
        if cap is not None and need > cap:
            raise ModelOutOfMemory(f"{for_label} ({need // _MIB} MiB) is larger than the {cap // _MIB} MiB the {self.backend.name} accelerator offers; "
                                   "sequential_offload runs it a block group at a time")
        while True:
            free = self.backend.free(self._gpu_used())
            if free is None or free >= need:
                return
            victim = self._lru(lambda e: e.tier == "gpu")
            if victim is None:
                raise ModelOutOfMemory(f"cannot fit {for_label} ({need // _MIB} MiB): {free // _MIB} MiB free on {self.backend.name} "
                                       "and every resident model is in use")
            self._move(victim, "cpu", f"make room for {for_label} ({need // _MIB} MiB)")

    # -- the SDK surface --

    def get(self, key: str, *, load: Callable[[], Any], bytes_hint: int | None = None, label: str = "", arch: str | None = None,
            offload: str | None = None) -> Entry:
        """The entry for `key`, loading it with `load()` (called without the lock held) when it is not
        resident. `offload` overrides the memory mode for this entry: whole, sequential or none."""
        with self._lock:
            entry = self._known(key)
        if entry is None:
            with self._key_locks.setdefault(key, threading.Lock()):
                with self._lock:
                    entry = self._known(key)
                    if entry is None:
                        self._enforce_ram(extra=int(bytes_hint or 0))
                if entry is None:
                    module = load()
                    with self._lock:
                        size = int(bytes_hint or module_nbytes(module))
                        entry = Entry(key=key, label=label or key, bytes=size, module=module, arch=arch, loader=load, policy=_policy(offload))
                        self._entries[key] = entry
                        self._dirty = True
                        log.info("loaded %s (%d MiB) into the cpu tier", entry.label, size // _MIB)
                        self._enforce_ram(keep=entry)
        self._notify()
        return entry

    def _known(self, key: str) -> Entry | None:
        entry = self._entries.get(key)
        if entry is not None:
            entry.touch()
            if entry.module is None:
                self._reload(entry)
                self._enforce_ram(keep=entry)
        return entry

    def materialize(self, handle: lx.ModelHandle) -> Entry:
        """The entry for a handle, rebuilt through the descriptor's registered loader after a restart."""
        with self._lock:
            entry = self._known(handle.key)
        if entry is None:
            d = handle.descriptor
            name = d.get("loader")
            if not name:
                raise lx.Unsupported(f"{handle.key} is not loaded and its descriptor names no loader")
            fn = loaders.lookup(str(name))
            entry = self.get(handle.key, load=lambda: fn(d), bytes_hint=d.get("bytes"), label=str(d.get("name") or handle.key), arch=handle.arch)
        self._notify()
        return entry

    @contextmanager
    def use(self, *entries: Entry, device: Any = None) -> Iterator[None]:
        """Pin `entries` for the call: make room by offloading the least recently used unpinned entries,
        place them per the memory mode (`device` = the CPU runs them in RAM), unpin on exit."""
        with self._lock:
            for e in entries:
                e.pins += 1
                e.touch()
        level, oom = None, False
        try:
            try:
                with self._lock:
                    level = self._level(entries, device)
                    for e in entries:
                        self._ready(e, level, device)
                self._notify()
                yield
            except BaseException as exc:
                if _is_oom(exc):
                    oom = True
                    with self._lock:
                        exc.add_note(self.oom_report(entries, level))
                raise
        finally:
            with self._lock:
                for e in entries:
                    e.pins -= 1
                self._release(entries, level, device)
                if oom:
                    self._recover()
                self._enforce_ram()
            self._notify()

    def _on_cpu(self, device: Any) -> bool:
        return device is not None and getattr(device, "type", device) == "cpu"

    def _level(self, entries: tuple[Entry, ...], device: Any) -> str:
        cap = self.backend.capacity()
        if cap is None or self._on_cpu(device):
            return "gpu"
        pinned_elsewhere = sum(e.bytes for e in self._entries.values() if e.tier == "gpu" and e.pins > 0 and e not in entries)
        sizes = [e.bytes for e in entries]
        return modes.choose(self._mode, total=sum(sizes), largest=max(sizes, default=0), available=cap - modes.reserve(cap) - pinned_elsewhere,
                            escalate=self._escalate)

    def _action(self, e: Entry, level: str) -> str:
        return e.policy or ("sequential" if level == "sequential_offload" else "whole")

    def _ready(self, e: Entry, level: str, device: Any) -> None:
        if e.module is None:
            self._reload(e)
        action = self._action(e, level)
        if self._on_cpu(device):
            if e.tier == "gpu":
                self._move(e, "cpu", "the call runs on the CPU")
            return
        if action == "none" or not self.backend.accelerated:
            return
        if action == "whole":
            if e.tier != "gpu":
                self._make_room(e.bytes, e.label)
                self._move(e, "gpu", f"use ({level})")
        else:
            self._sequential(e)

    def _sequential(self, e: Entry) -> None:
        if e.tier == "gpu":
            self._move(e, "cpu", "sequential offload keeps the module on the CPU")
        if e.hooks is None:
            e.hooks = self.group_offload_hook(self._torch, e.module, self.backend.device, "cpu")
            self._dirty = True
            log.info("group offloading on for %s: %s", e.label, getattr(e.hooks, "describe", lambda: "")())

    def _release(self, entries: tuple[Entry, ...], level: str | None, device: Any) -> None:
        """model_offload: a module goes back to the CPU right after its call. Others stay for the next run."""
        if level != "model_offload" or self._on_cpu(device):
            return
        for e in entries:
            if e.tier == "gpu" and self._action(e, level) == "whole":
                self._move(e, "cpu", "model_offload: back to the cpu after use")

    def offload(self, key: str, tier: str) -> None:
        with self._lock:
            e = self._entries.get(key)
            if e is None:
                return
            if e.pins:
                log.warning("not moving %s to %s: it is in use", e.label, tier)
            elif tier == "gpu" and not self.backend.accelerated:
                log.warning("not moving %s to the gpu tier: no accelerator", e.label)
            else:
                if tier == "gpu":
                    self._make_room(e.bytes, e.label)
                self._move(e, tier, "requested")
                self._enforce_ram(keep=e)
        self._notify()

    def unload(self, key: str) -> None:
        with self._lock:
            e = self._entries.get(key)
            if e is not None and not e.pins:
                self._detach(e)
                del self._entries[key]
                self._dirty = True
                log.info("unloaded %s", e.label)
        self._free_memory()
        self._notify()

    def unload_all(self) -> None:
        with self._lock:
            for key in [k for k, e in self._entries.items() if not e.pins]:
                self._detach(self._entries[key])
                del self._entries[key]
            self._dirty = True
            log.info("unloaded all models")
        self._free_memory()
        self._notify()

    def trim(self, target_free: int) -> None:
        """Offload the least recently used unpinned accelerator entries until `target_free` bytes are free."""
        with self._lock:
            while (free := self.backend.free(self._gpu_used())) is not None and free < target_free:
                victim = self._lru(lambda e: e.tier == "gpu")
                if victim is None:
                    log.warning("trim: %d MiB still short, every accelerator model is in use", (target_free - free) // _MIB)
                    break
                self._move(victim, "cpu", f"trim to {target_free // _MIB} MiB free")
            self._enforce_ram()
        self._notify()

    def prefetch(self, descriptor: dict[str, Any], tier: str) -> None:
        """Warm the model a descriptor names into `tier` (cpu by default) through its registered loader."""
        handle = lx.ModelHandle(descriptor=descriptor, key=str(descriptor.get("key") or descriptor.get("name") or ""), arch=str(descriptor.get("arch") or ""))
        if not handle.key:
            raise lx.UserError("a prefetch descriptor needs a key")
        e = self.materialize(handle)
        if tier != "cpu":
            self.offload(e.key, tier if tier == "mmap" or self.backend.accelerated else "cpu")

    # -- OOM, state --

    def oom_report(self, entries: tuple[Entry, ...], level: str | None) -> str:
        """What was where when memory ran out: the text attached to the error as a note."""
        info = self.backend.mem_info(self._gpu_used())
        lines = [f"memory report: mode {self._mode}{' (escalated retry)' if self._escalate else ''}, level {level}, "
                 f"backend {self.backend.name}" + (f", {info.free // _MIB} of {info.total // _MIB} MiB free" if info else ""),
                 "in this call: " + ", ".join(f"{e.label} ({e.bytes // _MIB} MiB, {e.tier})" for e in entries)]
        lines += [f"  {e.label}: {e.tier}, {e.bytes // _MIB} MiB, {'pinned' if e.pins else 'unpinned'}" for e in self._entries.values()]
        return "\n".join(lines)

    def _recover(self) -> None:
        """After an OOM: everything unpinned leaves the accelerator so the host's retry starts clean."""
        for e in [e for e in self._entries.values() if e.tier == "gpu" and not e.pins]:
            self._move(e, "cpu", "recovering from an out-of-memory failure")
        self._free_memory()

    def _free_memory(self) -> None:
        gc.collect()
        self.backend.release_cache()

    def state(self) -> p.ModelState:
        with self._lock:
            now = time.monotonic()
            entries = [p.ModelEntryState(key=e.key, label=e.label, arch=e.arch, bytes=e.bytes, tier=e.tier, pinned=e.pins > 0,
                                         last_used_ms=int((now - e.last_used) * 1000))
                       for e in sorted(self._entries.values(), key=lambda e: e.last_used)]
            return p.ModelState(entries=entries, vram=self.backend.mem_info(self._gpu_used()), ram=system.ram_info())


def _policy(offload_name: str | None) -> str | None:
    if offload_name is None:
        return None
    names = {"whole": "whole", "sequential": "sequential", "none": "none"}
    if offload_name not in names:
        raise lx.UserError(f"offload must be whole, sequential or none, got {offload_name!r}")
    return names[offload_name]
