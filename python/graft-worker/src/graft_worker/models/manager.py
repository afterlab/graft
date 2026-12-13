"""The model manager (`ctx.models`): entries by key, three tiers, LRU, pinning, memory modes, OOM capture.

Tiers: `gpu` (on the accelerator), `cpu` (in RAM), `mmap` (the RAM copy dropped; `loader` rebuilds it from
the memory-mapped weight file, which the OS page cache keeps cheap). Moves are logged on the
`graft.models` logger with their reason. Eviction takes the least recently used *unpinned* entry; a model
pinned by `use()` is never moved, whatever the pressure. `ram_budget_bytes` caps the `cpu` tier plus the pinned
host copies group offloading makes (excess goes to `mmap`), `vram_budget_bytes` caps the accelerator (it
emulates a smaller card). Residency (`graft.memory`): `keep_loaded` entries are never dropped to `mmap` or
evicted for headroom, skipped by `free_vram`, and leave the accelerator only when a call cannot fit otherwise;
`unload_after_use` is the engine's (it sends `unload` after the last consumer). Public methods may be called
from the executor thread and from the prefetch thread; `on_change` runs after the lock is released.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator

import graft as lx
from graft import loaders
from graft.memory import residency_of

from graft_worker import _protocol as p
from graft_worker import system
from graft_worker.models import modes, offload
from graft_worker.models.backend import Backend, TorchBackend
from graft_worker.models.entry import Entry

log = logging.getLogger("graft.models")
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

    def end_task(self) -> None:
        """After every task: pinned host blocks group offloading left in torch's host cache go back to the
        system (they are not reused by the next call and would otherwise stay with the process)."""
        if self.backend.pinned_host_bytes():
            with self._lock:
                gc.collect()
                self.backend.release_host_cache()

    def _notify(self) -> None:
        if self._dirty:
            self._dirty = False
            self.on_change()

    def _lru(self, keep: Callable[[Entry], bool], *, kept: bool = True) -> Entry | None:
        """The least recently used unpinned entry `keep` accepts; `keep_loaded` entries only when nothing
        else qualifies, and never when `kept` is False."""
        pool = [e for e in self._entries.values() if e.pins == 0 and keep(e)]
        normal = [e for e in pool if e.residency != "keep_loaded"]
        return min(normal or (pool if kept else []), key=lambda e: e.last_used, default=None)

    def _gpu_used(self) -> int:
        return sum(e.bytes for e in self._entries.values() if e.tier == "gpu")

    def _ram_used(self) -> int:
        """cpu-tier models plus the pinned host copies (group offloading), which count against the RAM budget."""
        return sum(e.bytes for e in self._entries.values() if e.tier == "cpu") + self.backend.pinned_host_bytes()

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
        if tier == "mmap":
            self.backend.release_host_cache()

    def _reload(self, e: Entry) -> None:
        """mmap -> cpu: rebuild the module from its loader (the weight file's pages are in the page cache), after
        making room for it under the RAM budget."""
        self._enforce_ram(extra=e.bytes, keep=e)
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
        # The pinned copies of the offloaded groups are garbage now: hand them back to the system.
        gc.collect()
        self.backend.release_host_cache()

    def _enforce_ram(self, extra: int = 0, keep: Entry | None = None) -> None:
        if not self.ram_budget:
            return
        while self._ram_used() + extra > self.ram_budget:
            victim = self._lru(lambda e: e.tier == "cpu" and e.loader is not None and e is not keep, kept=False)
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
            kept = " (kept loaded: it stays in RAM)" if victim.residency == "keep_loaded" else ""
            self._move(victim, "cpu", f"make room for {for_label} ({need // _MIB} MiB){kept}")

    def _headroom(self, entries: tuple[Entry, ...], level: str, device: Any, workspace: int) -> None:
        """Before a call: models not in it leave the accelerator until the call's models that still have to
        come in plus its workspace (auto without an estimate: the auto headroom) are free. Best effort: what
        cannot be freed is left to `_make_room` (models) and the allocator (activations)."""
        cap = self.backend.capacity()
        if cap is None or not self.backend.accelerated or self._on_cpu(device):
            return
        want = workspace or (modes.auto_headroom(cap) if self._mode == "auto" else 0)
        if not want:
            return
        incoming = sum(e.bytes for e in entries if e.tier != "gpu" and self._action(e, level) == "whole")
        reason = f"{want // _MIB} MiB {'workspace' if workspace else 'headroom'} for the call"
        while (free := self.backend.free(self._gpu_used())) is not None and free < incoming + want:
            victim = self._lru(lambda e: e.tier == "gpu" and e not in entries, kept=bool(workspace))
            if victim is None:
                return
            self._move(victim, "cpu", reason)

    # -- the SDK surface --

    def get(self, key: str, *, load: Callable[[], Any], bytes_hint: int | None = None, label: str = "", arch: str | None = None,
            offload: str | None = None, residency: str | None = None) -> Entry:
        """The entry for `key`, loading it with `load()` (called without the lock held) when it is not
        resident. `offload` overrides the memory mode for this entry: whole, sequential or none. `residency`
        (auto | keep_loaded | unload_after_use) is set when given, also on an entry already loaded."""
        wanted = None if residency is None else residency_of(residency)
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
                        entry = Entry(key=key, label=label or key, bytes=size, module=module, arch=arch, loader=load, policy=_policy(offload),
                                      residency=wanted or "auto")
                        self._entries[key] = entry
                        self._dirty = True
                        log.info("loaded %s (%d MiB) into the cpu tier", entry.label, size // _MIB)
                        self._enforce_ram(keep=entry)
        if wanted is not None:
            self.set_residency(entry, wanted)
        self._notify()
        return entry

    def set_residency(self, entry: Entry, residency: str) -> None:
        with self._lock:
            name = residency_of(residency)
            if entry.residency != name:
                log.info("%s: residency %s -> %s", entry.label, entry.residency, name)
                entry.residency = name
                self._dirty = True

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
            entry = self.get(handle.key, load=lambda: fn(d), bytes_hint=d.get("bytes"), label=str(d.get("name") or handle.key), arch=handle.arch,
                             residency=d.get("residency"))
        elif "residency" in handle.descriptor:
            self.set_residency(entry, handle.descriptor["residency"])
        self._notify()
        return entry

    @contextmanager
    def use(self, *entries: Entry, device: Any = None, workspace: int = 0) -> Iterator[None]:
        """Pin `entries` for the call: make room by offloading the least recently used unpinned entries,
        place them per the memory mode (`device` = the CPU runs them in RAM), unpin on exit. `workspace`:
        the call's activation estimate in bytes (see `modes`)."""
        workspace = max(0, int(workspace or 0))
        with self._lock:
            for e in entries:
                e.pins += 1
                e.touch()
        level, oom = None, False
        try:
            try:
                with self._lock:
                    level = self._level(entries, device, workspace)
                    self._headroom(entries, level, device, workspace)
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

    def _level(self, entries: tuple[Entry, ...], device: Any, workspace: int = 0) -> str:
        cap = self.backend.capacity()
        if cap is None or self._on_cpu(device):
            return "gpu"
        sizes = [e.bytes for e in entries]
        level = modes.choose(self._mode, total=sum(sizes), available=self._available(entries, cap), escalate=self._escalate,
                             workspace=workspace, joined=len(entries) > 1)
        if level == "sequential_offload" and self._mode != level:
            log.info("%s run in sequential offload (%s mode%s): %d MiB of models%s", ", ".join(e.label for e in entries), self._mode,
                     ", retry" if self._escalate else "", sum(sizes) // _MIB, f" + {workspace // _MIB} MiB workspace" if workspace else "")
        return level

    def _available(self, entries: tuple[Entry, ...], cap: int) -> int:
        """What a call may plan for: the device's free memory (what other programs hold is not free) plus what
        this worker's accelerator models not in use by other calls hold (they can leave), minus the reserve;
        never more than capacity minus the reserve minus models in use by other calls."""
        resident = [e for e in self._entries.values() if e.tier == "gpu"]
        pinned_elsewhere = sum(e.bytes for e in resident if e.pins > 0 and e not in entries)
        planned = cap - modes.reserve(cap) - pinned_elsewhere
        free = self.backend.free(self._gpu_used())
        if free is None:
            return planned
        return min(planned, free + sum(e.bytes for e in resident) - pinned_elsewhere - modes.reserve(cap))

    def fits(self, workspace: int, *entries: Entry) -> bool:
        """Whether `entries` (whole) plus `workspace` bytes fit once every model not in use leaves the
        accelerator. True without an accelerator."""
        cap = self.backend.capacity()
        if cap is None or not self.backend.accelerated:
            return True
        with self._lock:
            return sum(e.bytes for e in entries) + max(0, int(workspace)) <= self._available(tuple(entries), cap)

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

    def _drop(self, e: Entry, reason: str) -> None:
        self._detach(e)
        e.module = None
        del self._entries[e.key]
        self._dirty = True
        log.info("unloaded %s (%d MiB, %s): %s", e.label, e.bytes // _MIB, e.tier, reason)

    def unload(self, key: str) -> None:
        """Drop one model (kept-loaded ones too: this is an explicit request); one in use stays."""
        with self._lock:
            e = self._entries.get(key)
            if e is not None and e.pins:
                log.warning("not unloading %s: it is in use", e.label)
            elif e is not None:
                self._drop(e, "requested")
        self._free_memory()
        self._notify()

    def unload_all(self) -> None:
        with self._lock:
            for e in [e for e in self._entries.values() if not e.pins]:
                self._drop(e, "unload all models")
            self._dirty = True
        self._free_memory()
        self._notify()

    def free_vram(self, mode: str, target_free: int | None = None) -> None:
        """The Free VRAM node and action. `offload`: accelerator models go to the cpu tier; `unload`: models
        leave the worker; `trim`: offload least recently used accelerator models until `target_free` bytes
        are free. Models in use or kept loaded stay. Then the accelerator cache and the pinned host cache are
        emptied."""
        with self._lock:
            idle = [e for e in self._entries.values() if not e.pins and e.residency != "keep_loaded"]
            if mode == "offload":
                for e in [e for e in idle if e.tier == "gpu"]:
                    self._move(e, "cpu", "free VRAM (offload)")
            elif mode == "unload":
                for e in idle:
                    self._drop(e, "free VRAM (unload)")
            elif mode == "trim":
                target = int(target_free or 0)
                while (free := self.backend.free(self._gpu_used())) is not None and free < target:
                    victim = self._lru(lambda e: e.tier == "gpu", kept=False)
                    if victim is None:
                        log.info("free VRAM (trim): %d MiB short of %d MiB free; the rest is in use or kept loaded", (target - free) // _MIB, target // _MIB)
                        break
                    self._move(victim, "cpu", f"free VRAM (trim to {target // _MIB} MiB free)")
            else:
                raise lx.UserError(f"free_vram mode must be offload, unload or trim, got {mode!r}")
            self._free_memory()
            self._enforce_ram()
            self._dirty = True
        self._notify()

    def trim(self, target_free: int) -> None:
        """Offload the least recently used unpinned accelerator entries until `target_free` bytes are free
        (the scheduler's estimate before a task; kept-loaded models stay)."""
        with self._lock:
            while (free := self.backend.free(self._gpu_used())) is not None and free < target_free:
                victim = self._lru(lambda e: e.tier == "gpu", kept=False)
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
        lines += [f"  {e.label}: {e.tier}, {e.bytes // _MIB} MiB, {'pinned' if e.pins else 'unpinned'}, {e.residency}" for e in self._entries.values()]
        if pinned := self.backend.pinned_host_bytes():
            lines.append(f"pinned host memory: {pinned // _MIB} MiB")
        return "\n".join(lines)

    def _recover(self) -> None:
        """After an OOM: everything unpinned leaves the accelerator so the host's retry starts clean. That
        includes group-offloaded models: the groups the failed call had moved in are still on the card."""
        for e in [e for e in self._entries.values() if not e.pins and (e.tier == "gpu" or e.hooks is not None)]:
            if e.tier == "gpu":
                self._move(e, "cpu", "recovering from an out-of-memory failure")
            elif e.hooks.removable or e.loader is not None:
                self._detach(e)
        self._free_memory()

    def _free_memory(self) -> None:
        gc.collect()
        self.backend.release_cache()
        self.backend.release_host_cache()

    def state(self) -> p.ModelState:
        with self._lock:
            now = time.monotonic()
            entries = [p.ModelEntryState(key=e.key, label=e.label, arch=e.arch, bytes=e.bytes, tier=e.tier, pinned=e.pins > 0,
                                         last_used_ms=int((now - e.last_used) * 1000), residency=e.residency)
                       for e in sorted(self._entries.values(), key=lambda e: e.last_used)]
            return p.ModelState(entries=entries, vram=self.backend.mem_info(self._gpu_used()), ram=system.ram_info(),
                                pinned_host_bytes=self.backend.pinned_host_bytes() or None)


def _policy(offload_name: str | None) -> str | None:
    if offload_name is None:
        return None
    names = {"whole": "whole", "sequential": "sequential", "none": "none"}
    if offload_name not in names:
        raise lx.UserError(f"offload must be whole, sequential or none, got {offload_name!r}")
    return names[offload_name]
