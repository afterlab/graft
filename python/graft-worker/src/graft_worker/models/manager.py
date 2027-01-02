"""The model manager (`ctx.models`): entries by key, three tiers, LRU, pinning, memory modes, OOM capture.

Tiers: `gpu` (on the accelerator), `cpu` (in RAM), `mmap` (the RAM copy dropped; `loader` rebuilds it from
the memory-mapped weight file, which the OS page cache keeps cheap). Moves are logged on the
`graft.models` logger with their reason. Eviction takes the least recently used *unpinned* entry; a model
pinned by `use()` is never moved, whatever the pressure. `ram_budget_bytes` caps the `cpu` tier plus the pinned
host copies streaming makes (excess goes to `mmap`), `vram_budget_bytes` caps the accelerator (it
emulates a smaller card). Streamed entries (`sequential_offload`, `offload.BlockStreamer`) stay in the `cpu` tier while
the part they keep on the accelerator (rest, resident blocks, slots, what patches keep beside them) counts as accelerator memory.
When room is needed idle whole models leave first; a streamed one then gives back what is missing, in whole blocks, and is taken off only if
that is not enough. A descriptor's `budget_gb` caps what its entry may hold on the accelerator (a larger
model streams with partial residency inside it). Text encoders (descriptors with a `device`) go to `mmap` after
use when `free_after_encode` asks for it, or by default when one over 8 GB is idle and a model over 12 GB comes in. Residency (`graft.memory`): `keep_loaded` entries are never dropped to `mmap` or
evicted for headroom, skipped by `free_vram`, and leave the accelerator only when a call cannot fit otherwise;
`unload_after_use` is the engine's (it sends `unload` after the last consumer). `ram_keep_free_bytes` is the available system
memory below which idle `cpu`-tier models go to `mmap` too, whatever the budget says. The models of a `call` (the assistant's) are the first
to leave whatever is short, and `yield_card` takes them off the accelerator before a run needs it. Public methods may be called
from the executor thread and from the prefetch thread; `on_change` runs after the lock is released.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator

import graft as g
from graft import loaders
from graft.memory import held_caches, is_out_of_memory, residency_of

from graft_worker import _protocol as p
from graft_worker import ram, system
from graft_worker.models import learned, modes, offload
from graft_worker.models.backend import Backend, TorchBackend
from graft_worker.models.entry import Entry

log = logging.getLogger("graft.models")
_MB = 1_000_000
ENCODER_FREE_BYTES = 8_000_000_000  # free_after_encode auto: encoders over this ...
DIT_PHASE_BYTES = 12_000_000_000  # ... leave when a model over this is loaded or placed
GROW_BLOCKS = 2  # a streamed model that gave blocks back takes more again only when this many fit: it does not swing between two sizes


def _size(n: int) -> str:
    """Decimal units, as the engine and the memory card print sizes."""
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB"


class ModelOutOfMemory(MemoryError):
    """The models of a call do not fit even after offloading everything unpinned, or streamed a block at a time."""


def module_nbytes(module: Any) -> int:
    """Parameter and buffer bytes of a torch module; 0 for anything else."""
    if not (hasattr(module, "parameters") and hasattr(module, "buffers")):
        return 0
    return sum(t.numel() * t.element_size() for t in [*module.parameters(), *module.buffers()])


class ModelManager:
    def __init__(self, torch: Any = None, device_index: int = 0, *, vram_budget_bytes: int | None = None,
                 ram_budget_bytes: int | None = None, ram_keep_free_bytes: int | None = None, backend: Backend | None = None) -> None:
        self._entries: dict[str, Entry] = {}
        self._torch = torch
        if torch is not None:
            offload.remember_files(torch)
        self.backend: Backend = backend or TorchBackend(torch, device_index, vram_budget_bytes)
        self.ram_budget = ram_budget_bytes
        self.ram_keep_free = ram_keep_free_bytes
        self._over_budget = False  # said once, until the models fit again
        self._lock = threading.RLock()
        self._key_locks: dict[str, threading.Lock] = {}
        self._dirty = False
        self._mode, self._escalate = "auto", False
        self.assistant = False  # whether the task that runs is a `call`: the models it uses are marked
        self.on_change: Callable[[], None] = lambda: None
        self._says = threading.local()  # who is told that this thread's task reads or moves a model (`reporting`)
        # The streaming hook: (torch, module, onload device, offload device, available=bytes) -> handle with remove(),
        # describe(), and optionally replan(available) and device_bytes().
        self.group_offload_hook: Callable[..., Any] = offload.install
        self._knobs: dict[str, dict[str, Any]] = {}  # per key: budget (bytes), encoder, free_after, stream
        self._size: tuple[Any, ...] = ()  # the node call that runs (`learned.call_size`)
        self._lessons: dict[tuple[Any, ...], learned.Lesson] = {}  # (size, model keys) -> what running out of memory taught
        self._planned: dict[str, int] = {}  # key -> the bytes a streamed entry was last planned for
        self._gives_more = False  # whether the call that ran out of memory last could still hold less of its models

    # -- what is said of loading --

    @contextmanager
    def reporting(self, say: Callable[[bool], None]) -> Iterator[None]:
        """While this is open, `say(True)` when this thread starts to read a model from disk or to move one to the card, and
        `say(False)` when it is done. Loads inside loads are one. Other threads (prefetch) say nothing."""
        before = getattr(self._says, "say", None), getattr(self._says, "depth", 0)
        self._says.say, self._says.depth = say, 0
        try:
            yield
        finally:
            self._says.say, self._says.depth = before

    @contextmanager
    def _loading(self) -> Iterator[None]:
        say = getattr(self._says, "say", None)
        if say is None:
            yield
            return
        self._says.depth += 1
        try:
            if self._says.depth == 1:
                say(True)
            yield
        finally:
            self._says.depth -= 1
            if self._says.depth == 0:
                say(False)

    # -- bookkeeping --

    def begin_task(self, mode: str, *, escalate: bool = False) -> None:
        """The memory mode of the task about to run (`auto | gpu | model_offload | sequential_offload`). Its retry after an
        out-of-memory failure (`escalate`) starts without idle models on the accelerator: a task that uses no model itself
        would otherwise meet the same full card again."""
        self._mode, self._escalate = (mode if mode in modes.MODES else "auto"), escalate
        if escalate:
            with self._lock:
                self._recover()
            self._notify()

    def begin_call(self, size: tuple[Any, ...]) -> None:
        """The node call about to run (`learned.call_size`): what running out of memory teaches is kept for calls of the same size."""
        self._size, self._gives_more = size, False

    @property
    def gives_more(self) -> bool:
        """After a call that ran out of memory: whether the next try holds less of its models."""
        return self._gives_more

    def end_task(self) -> None:
        """After every task: pinned host blocks group offloading left in torch's host cache go back to the
        system (they are not reused by the next call and would otherwise stay with the process)."""
        if self.backend.pinned_host_bytes() > offload.PINNED.used:  # torch's cached pinned blocks (ours are live)
            with self._lock:
                gc.collect()
                self.backend.release_host_cache()

    def _notify(self) -> None:
        if self._dirty:
            self._dirty = False
            self.on_change()

    def _lru(self, keep: Callable[[Entry], bool], *, kept: bool = True) -> Entry | None:
        """The least recently used unpinned entry `keep` accepts, the assistant's before those of runs and whole ones on the accelerator before
        streamed ones; `keep_loaded` entries only when nothing else qualifies, and never when `kept` is False."""
        pool = [e for e in self._entries.values() if e.pins == 0 and keep(e)]
        normal = [e for e in pool if e.residency != "keep_loaded"]
        return min(normal or (pool if kept else []), key=lambda e: (not e.assistant, e.tier != "gpu", e.last_used), default=None)

    def _streamed(self, e: Entry) -> int:
        """Accelerator bytes a streamed entry holds (its rest, resident blocks and slots, and what patches keep beside them)."""
        size = getattr(e.hooks, "device_bytes", None) if e.hooks is not None else None
        return int(size()) if size is not None else 0

    def _gpu_bytes(self, e: Entry) -> int:
        return e.bytes if e.tier == "gpu" else self._streamed(e)

    def _holds_gpu(self, e: Entry) -> bool:
        return self._gpu_bytes(e) > 0

    def _gpu_used(self) -> int:
        return sum(self._gpu_bytes(e) for e in self._entries.values())

    def _evict(self, e: Entry, reason: str) -> None:
        """Free what an idle entry holds on the accelerator: a resident one moves to the cpu tier, a streamed one loses
        its streaming (rebuilt on its next use)."""
        if e.tier == "gpu":
            self._move(e, "cpu", reason)
        else:
            self._detach(e)
            self._dirty = True
            self.backend.release_cache()
            log.info("streaming of %s taken off: %s", e.label, reason)

    def _give(self, e: Entry, short: Callable[[], int], reason: str) -> None:
        """An idle entry gives back the `short()` bytes that are missing: a streamed one in whole blocks where that is enough; else it leaves
        the accelerator."""
        shrink = getattr(e.hooks, "shrink", None) if e.tier != "gpu" else None
        if shrink is not None:
            self._left_card(e)
            missing = short()
            if missing <= 0:
                return
            try:
                done = shrink(missing)
            except Exception as exc:
                if not is_out_of_memory(exc):
                    raise
                done = False
            if done:
                self._dirty = True
                self.backend.release_cache()
                log.info("%s gives %s back: %s; %s", e.label, _size(missing), reason, e.hooks.describe())
                return
        self._evict(e, reason)

    def _ram_used(self) -> int:
        """cpu-tier models plus the pinned host copies (group offloading), which count against the RAM budget."""
        return sum(e.bytes for e in self._entries.values() if e.tier == "cpu") + self.backend.pinned_host_bytes() + self._held_bytes()

    def _held_bytes(self) -> int:
        """Host memory plugins keep outside any model (graft.memory.hold_cache): parsed LoRA files and the like."""
        return sum(self._held_size(h) for h in held_caches())

    @staticmethod
    def _held_size(h: Any) -> int:
        try:
            return max(0, int(h.size()))
        except Exception:  # noqa: BLE001 - a plugin's counter must not break the memory picture
            log.exception("could not size the cache %s", h.key)
            return 0

    def _release_held(self, reason: str, key: str | None = None) -> int:
        """Drop the caches plugins declared (all, or the one `key`); returns the bytes they held."""
        freed = 0
        for h in held_caches():
            if key is not None and h.key != key:
                continue
            n = self._held_size(h)
            if not n:
                continue
            try:
                h.release()
            except Exception:  # noqa: BLE001
                log.exception("could not release the cache %s", h.key)
                continue
            freed += n
            self._dirty = True
            log.info("released %s (%d MB): %s", h.label, n // _MB, reason)
        return freed

    # -- tier moves --

    def _move(self, e: Entry, tier: str, reason: str) -> None:
        src = e.tier
        if src == tier:
            return
        if tier == "mmap":
            if e.loader is None:
                raise g.Unsupported(f"{e.label} cannot be dropped to the mmap tier: it has no loader")
            self._detach(e)
            e.module = None
        else:
            self._detach(e)  # hooks never survive a tier change
            if e.module is None:  # mmap -> cpu/gpu, or a module dropped because its hooks could not come off
                self._reload(e)
            if tier == "gpu":
                with self._loading():
                    self.backend.to_device(e.module)
            elif src == "gpu":
                self.backend.to_host(e.module)
                self._left_card(e)
        e.tier = tier
        self._dirty = True
        log.info("moved %s %s -> %s (%s): %s", e.label, src, tier, _size(e.bytes), reason)
        if tier != "gpu" and src == "gpu":
            self.backend.release_cache()
        if tier == "mmap":
            self.backend.release_host_cache()

    @staticmethod
    def _left_card(e: Entry) -> None:
        """The module's weights left the accelerator: so do tensors a plugin put there beside them (`_graft_left_card`, a function in the
        module's `__dict__`: the side paths of a LoRA)."""
        release = getattr(e.module, "__dict__", {}).get("_graft_left_card")
        if release is not None:
            release()

    def _reload(self, e: Entry) -> None:
        """mmap -> cpu: rebuild the module from its loader (the weight file's pages are in the page cache), after
        making room for it under the RAM budget."""
        self._enforce_ram(extra=e.bytes, keep=e)
        if e.assistant:
            self._room_in_ram(e.bytes, e.label, keep=e)
        t0 = time.monotonic()
        with self._loading():
            e.module = e.loader()  # type: ignore[misc] - entries without a loader never reach the mmap tier
        e.tier = "cpu"
        self._dirty = True
        log.info("reloaded %s mmap -> cpu (%s) in %d ms", e.label, _size(e.bytes), (time.monotonic() - t0) * 1000)

    def _room_in_ram(self, need: int, label: str, keep: Entry | None = None) -> None:
        """The assistant's model is read into RAM whole before it goes to the card. When it cannot be there even with every idle model
        of a run dropped to its file, it is not read at all: the step says that there is not enough memory instead of the system
        ending the worker (a 17 GB model on a PC with 16 GB of RAM)."""
        if self._over_budget:
            raise ModelOutOfMemory(f"{label} ({need // _MB} MB) does not fit the {self.ram_budget // _MB} MB of RAM that models may take "
                                   "on this PC; it is read into RAM before it goes to the card")
        free = self._available_ram()
        while free < need and (e := self._lru(lambda e: e.tier == "cpu" and e.loader is not None and e is not keep, kept=False)) is not None:
            self._move(e, "mmap", f"{label} is read into RAM ({_size(need)})")
            gc.collect()
            ram.give_back()
            free = self._available_ram()
        if free < need:
            raise ModelOutOfMemory(f"{label} ({need // _MB} MB) does not fit the {free // _MB} MB of RAM available; "
                                   "it is read into RAM before it goes to the card")

    def _detach(self, e: Entry) -> None:
        """Take group-offload hooks off an entry; hooks that cannot be removed cost the module (rebuilt on use)."""
        if e.hooks is None:
            return
        if not e.hooks.remove():
            if e.loader is None:
                raise g.Unsupported(f"{e.label} was group-offloaded by diffusers and cannot be moved without a loader")
            e.module = None
            e.tier = "mmap"
        self._left_card(e)
        log.info("removed group offloading from %s", e.label)
        e.hooks = None
        # The pinned copies of the offloaded groups are garbage now: hand them back to the system.
        self.backend.release_host_cache()

    def _enforce_ram(self, extra: int = 0, keep: Entry | None = None) -> None:
        def victim() -> Entry | None:
            return self._lru(lambda e: e.tier == "cpu" and e.loader is not None and e is not keep, kept=False)

        while self.ram_budget and self._ram_used() + extra > self.ram_budget:
            e = victim()
            if e is None:
                if self._release_held("RAM budget exceeded"):  # parsed files are read again when needed
                    continue
                if not self._over_budget:
                    log.warning("RAM budget of %d MB exceeded by %d MB: every cpu-tier model is pinned or cannot be reloaded",
                                self.ram_budget // _MB, (self._ram_used() + extra - self.ram_budget) // _MB)
                self._over_budget = True
                break
            self._move(e, "mmap", f"RAM budget of {self.ram_budget // _MB} MB exceeded")
        else:
            self._over_budget = False
        self._enforce_available(victim)

    def _enforce_available(self, victim: Callable[[], Entry | None]) -> None:
        """The rest of the system needs room too: while less than `ram_keep_free` would stay available, idle models leave
        RAM. Stops at the first one that gave nothing back: its weights are the file's own pages, which the system
        already counts as available and takes without writing them anywhere."""
        if not self.ram_keep_free:
            return
        free = self._available_ram()
        while free < self.ram_keep_free and (e := victim()) is not None:
            self._move(e, "mmap", f"only {_size(free)} of system memory available, {_size(self.ram_keep_free)} are kept free")
            gc.collect()
            ram.give_back()
            before, free = free, self._available_ram()
            if free < before + e.bytes // 4:
                return

    def _available_ram(self) -> int:
        return int(system.ram_info().free)

    def _make_room(self, need: int, for_label: str) -> None:
        cap = self.backend.capacity()
        if cap is not None and need > cap:
            raise ModelOutOfMemory(f"{for_label} ({need // _MB} MB) is larger than the {cap // _MB} MB the {self.backend.name} accelerator offers; "
                                   "sequential_offload runs it a block group at a time")
        while True:
            free = self.backend.free(self._gpu_used())
            if free is None or free >= need:
                return
            victim = self._lru(self._holds_gpu)
            if victim is None:
                raise ModelOutOfMemory(f"cannot fit {for_label} ({need // _MB} MB): {free // _MB} MB free on {self.backend.name} "
                                       "and every resident model is in use")
            kept = " (kept loaded: it stays in RAM)" if victim.residency == "keep_loaded" else ""
            self._give(victim, lambda: need - (self.backend.free(self._gpu_used()) or 0), f"make room for {for_label} ({need // _MB} MB){kept}")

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
        reason = f"{want // _MB} MB {'workspace' if workspace else 'headroom'} for the call"
        while (free := self.backend.free(self._gpu_used())) is not None and free < incoming + want:
            victim = self._lru(lambda e: self._holds_gpu(e) and e not in entries, kept=bool(workspace))
            if victim is None:
                return
            self._give(victim, lambda: incoming + want - (self.backend.free(self._gpu_used()) or 0), reason)

    def make_way(self, *entries: Entry, device: Any = None, workspace: int = 0) -> None:
        """Before `use` with the same arguments: idle models leave the accelerator until those of `entries` that will be placed whole fit with
        the reserve beside them. Nothing leaves for models that stream (their plan makes its own room) or that cannot fit anyway, and the
        models of the call stay."""
        with self._lock:
            cap = self.backend.capacity()
            if cap is None or not self.backend.accelerated or self._on_cpu(device):
                return
            lesson = self._lesson(entries, device)
            if lesson is not None:
                workspace = max(workspace, lesson.workspace)
            level = self._level(entries, device, workspace, lesson, say=False)
            coming = [e for e in entries if e.tier != "gpu" and self._action(e, level) == "whole"]
            need = sum(e.bytes for e in coming) + modes.reserve(cap)
            if not coming or need > cap:
                return
            self._trim(need - sum(self._streamed(e) for e in coming), keep=entries)
            self._free_memory()
            self._enforce_ram()
        self._notify()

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
                        self._phase_switch(int(bytes_hint or 0), key)
                        self._enforce_ram(extra=int(bytes_hint or 0))
                        if self.assistant:
                            self._room_in_ram(int(bytes_hint or 0), label or key)
                if entry is None:
                    with self._loading():
                        module = load()
                    with self._lock:
                        size = int(bytes_hint or module_nbytes(module))
                        entry = Entry(key=key, label=label or key, bytes=size, module=module, arch=arch, loader=load, policy=_policy(offload),
                                      residency=wanted or "auto", assistant=self.assistant)
                        self._entries[key] = entry
                        self._dirty = True
                        log.info("loaded %s (%d MB) into the cpu tier", entry.label, size // _MB)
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
            entry.assistant = self.assistant
            if entry.module is None:
                self._reload(entry)
                self._enforce_ram(keep=entry)
        return entry

    def materialize(self, handle: g.ModelHandle) -> Entry:
        """The entry for a handle, rebuilt through the descriptor's registered loader after a restart."""
        with self._lock:
            entry = self._known(handle.key)
        if entry is None:
            d = handle.descriptor
            name = d.get("loader")
            if not name:
                raise g.Unsupported(f"{handle.key} is not loaded and its descriptor names no loader")
            fn = loaders.lookup(str(name))
            entry = self.get(handle.key, load=lambda: fn(d), bytes_hint=d.get("bytes"), label=str(d.get("name") or handle.key), arch=handle.arch,
                             residency=d.get("residency"))
        elif "residency" in handle.descriptor:
            self.set_residency(entry, handle.descriptor["residency"])
        with self._lock:
            self._configure(entry, handle.descriptor)
        self._notify()
        return entry

    def _configure(self, e: Entry, d: dict[str, Any]) -> None:
        """Descriptor knobs: `budget_gb` (accelerator bytes the entry may hold; larger models stream inside it) and, for
        text encoders (a `device` key), `device: stream` (always streamed) and `free_after_encode` (auto | true | false)."""
        k = self._knobs.setdefault(e.key, {})
        budget = d.get("budget_gb")
        try:
            k["budget"] = int(float(budget) * 1e9) if budget not in (None, "", "auto") and float(budget) > 0 else None
        except (TypeError, ValueError):
            raise g.UserError(f"budget_gb must be a number of GB, got {budget!r}") from None
        if "device" in d:
            k["encoder"] = True
            fa = d.get("free_after_encode", "auto")
            k["free_after"] = fa if isinstance(fa, bool) else {"true": True, "false": False}.get(str(fa).lower(), "auto")
            if d.get("device") == "stream":
                if e.policy is None:
                    e.policy, k["stream"] = "sequential", True
            elif k.pop("stream", False):
                e.policy = None

    def set_budget(self, entry: Entry, nbytes: int | None) -> None:
        """The partial-residency budget of one entry (accelerator bytes; None: no cap), as `budget_gb` sets it."""
        with self._lock:
            self._knobs.setdefault(entry.key, {})["budget"] = int(nbytes) if nbytes else None

    def _budget(self, e: Entry) -> int | None:
        return self._knobs.get(e.key, {}).get("budget")

    def _encoder(self, e: Entry) -> bool:
        return bool(self._knobs.get(e.key, {}).get("encoder"))

    def _phase_switch(self, incoming: int, key: str, keep: tuple[Entry, ...] = ()) -> None:
        """Before a model over 12 GB is loaded or placed: idle encoders over 8 GB whose `free_after_encode` is not
        false go to the mmap tier (their accelerator and RAM copies are dropped; the file pages stay cached)."""
        if incoming <= DIT_PHASE_BYTES:
            return
        for e in list(self._entries.values()):
            k = self._knobs.get(e.key, {})
            if (k.get("encoder") and k.get("free_after") is not False and e.key != key and e not in keep and e.pins == 0
                    and e.bytes > ENCODER_FREE_BYTES and e.tier != "mmap" and e.loader is not None and e.residency != "keep_loaded"):
                self._move(e, "mmap", f"free_after_encode: a {_size(incoming)} model comes in")

    def _after_encode(self, entries: tuple[Entry, ...]) -> None:
        """After an encoder's use: `free_after_encode: true` drops it to mmap; `auto` does when it is over 8 GB and a
        model over 12 GB is already known (it is placed next)."""
        big = any(not self._encoder(o) and o.bytes > DIT_PHASE_BYTES for o in self._entries.values())
        for e in entries:
            k = self._knobs.get(e.key, {})
            if not k.get("encoder") or e.pins or e.loader is None or e.tier == "mmap" or e.residency == "keep_loaded":
                continue
            fa = k.get("free_after", "auto")
            if fa is True or (fa == "auto" and e.bytes > ENCODER_FREE_BYTES and big):
                self._move(e, "mmap", "free_after_encode" + (" (a model over 12 GB runs next)" if fa == "auto" else ""))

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
                e.assistant = self.assistant
        level, oom, placed = None, False, False
        try:
            try:
                with self._lock:
                    lesson = self._lesson(entries, device)
                    if lesson is not None:
                        workspace = max(workspace, lesson.workspace)
                    level = self._level(entries, device, workspace, lesson)
                    if not self._on_cpu(device):
                        for e in entries:
                            if not self._encoder(e):
                                self._phase_switch(e.bytes, e.key, entries)
                    self._headroom(entries, level, device, workspace)
                    for e in entries:
                        self._ready(e, level, device, workspace, None if lesson is None else lesson.keep.get(e.key))
                self._notify()
                placed = True
                yield
            except BaseException as exc:
                if is_out_of_memory(exc):
                    oom = True
                    with self._lock:
                        exc.add_note(self.oom_report(entries, level))
                        self._learn(entries, device, exc, placed)
                raise
        finally:
            with self._lock:
                for e in entries:
                    e.pins -= 1
                self._release(entries, level, device)
                if oom:
                    self._recover()
                else:
                    self._after_encode(entries)
                self._enforce_ram()
            self._notify()

    def _on_cpu(self, device: Any) -> bool:
        return device is not None and getattr(device, "type", device) == "cpu"

    def _lesson(self, entries: tuple[Entry, ...], device: Any) -> learned.Lesson | None:
        """What this call learned when it ran out of memory, while that still holds: on the host's retry, and later as long as the whole
        models and what the call needs do not fit together. A mode that keeps models whole is the user's choice and stays."""
        cap = self.backend.capacity()
        lesson = self._lessons.get((self._size, *(e.key for e in entries)))
        if lesson is None or cap is None or self._on_cpu(device):
            return None
        if self._escalate:
            return lesson
        if self._mode not in ("auto", "sequential_offload") or sum(e.bytes for e in entries) + lesson.workspace <= self._available(entries, cap):
            return None
        return lesson

    def _learn(self, entries: tuple[Entry, ...], device: Any, exc: BaseException, placed: bool) -> None:
        """Plan the next try of a call that ran out of the accelerator's memory (`learned`); `placed`: its models were in place."""
        self._gives_more = False
        if not self.backend.accelerated or self._on_cpu(device) or not learned.of_the_card(exc):
            return
        held = {}
        for e in entries:
            if self._action(e, "sequential_offload") == "sequential":
                planned = self._planned.get(e.key, e.bytes)
                held[e.key] = self._gpu_bytes(e) or min(e.bytes, planned)
                self._gives_more |= planned > 0 and not getattr(e.hooks, "least", False)
        if not self._gives_more:
            return
        key = (self._size, *(e.key for e in entries))
        lesson = self._lessons.setdefault(key, learned.Lesson())
        taken, asked = 0, learned.asked_for(exc)
        if placed:
            taken = max(0, max(learned.allocated(exc), self.backend.allocated()) - self._gpu_used())
            lesson.need = max(lesson.need, taken + asked)
        lesson.keep = {k: 0 if self._escalate else n // 2 for k, n in held.items()}
        log.info("out of memory with %s of %s on the card, %s taken by the call, %s more asked for, %s free: the next try keeps %s free beside the "
                 "model and holds at most %s of it", _size(sum(held.values())), ", ".join(e.label for e in entries), _size(taken), _size(asked), _size(learned.free(exc)),
                 _size(lesson.workspace), _size(sum(lesson.keep.values())))

    def _level(self, entries: tuple[Entry, ...], device: Any, workspace: int = 0, lesson: learned.Lesson | None = None, *, say: bool = True) -> str:
        cap = self.backend.capacity()
        if cap is None or self._on_cpu(device):
            return "gpu"
        sizes = [e.bytes for e in entries]
        if lesson is not None and not self._escalate and self._mode == "auto":
            if say:
                log.info("%s streamed from the start: this call ran out of memory before", ", ".join(e.label for e in entries))
            return "sequential_offload"
        level = modes.choose(self._mode, total=sum(sizes), available=self._available(entries, cap), escalate=self._escalate,
                             workspace=workspace, joined=len(entries) > 1)
        if say and level == "sequential_offload" and self._mode != level:
            log.info("%s run in sequential offload (%s mode%s): %d MB of models%s", ", ".join(e.label for e in entries), self._mode,
                     ", retry" if self._escalate else "", sum(sizes) // _MB, f" + {workspace // _MB} MB workspace" if workspace else "")
        return level

    def _available(self, entries: tuple[Entry, ...], cap: int) -> int:
        """What a call may plan for: the device's free memory (what other programs hold is not free) plus what
        this worker's accelerator models not in use by other calls hold (they can leave), minus the reserve;
        never more than capacity minus the reserve minus models in use by other calls."""
        resident = [e for e in self._entries.values() if self._holds_gpu(e)]
        pinned_elsewhere = sum(self._gpu_bytes(e) for e in resident if e.pins > 0 and e not in entries)
        planned = cap - modes.reserve(cap) - pinned_elsewhere
        free = self.backend.free(self._gpu_used())
        if free is None:
            return planned
        return min(planned, free + sum(self._gpu_bytes(e) for e in resident) - pinned_elsewhere - modes.reserve(cap))

    def fits(self, workspace: int, *entries: Entry) -> bool:
        """Whether `entries` (whole) plus `workspace` bytes fit once every model not in use leaves the
        accelerator. True without an accelerator."""
        cap = self.backend.capacity()
        if cap is None or not self.backend.accelerated:
            return True
        with self._lock:
            return sum(e.bytes for e in entries) + max(0, int(workspace)) <= self._available(tuple(entries), cap)

    def _action(self, e: Entry, level: str) -> str:
        if e.policy:
            return e.policy
        budget = self._budget(e)
        if level == "sequential_offload" or (budget is not None and e.bytes > budget):
            return "sequential"
        return "whole"

    def _ready(self, e: Entry, level: str, device: Any, workspace: int = 0, keep: int | None = None) -> None:
        if e.module is None:
            self._reload(e)
        action = self._action(e, level)
        if self._on_cpu(device):
            if e.tier == "gpu" or self._streamed(e):
                self._evict(e, "the call runs on the CPU")
            return
        if action == "none" or not self.backend.accelerated:
            return
        if action == "whole":
            self._planned.pop(e.key, None)
            if e.tier != "gpu":
                if self._streamed(e):
                    self._evict(e, "it fits as a whole now")
                self._make_room(e.bytes, e.label)
                self._move(e, "gpu", f"use ({level})")
        else:
            self._sequential(e, workspace, keep)

    def _stream_room(self, e: Entry, workspace: int, keep: int | None = None) -> int:
        """Accelerator bytes a streamed entry may hold for this call: the free memory (what other programs hold is not
        free) plus what it holds already, minus the call's workspace (the auto headroom without an estimate) and the
        reserve, capped by its budget and by `keep` (what it may hold after running out of memory). Idle models leave first while that
        is less than the whole entry."""
        cap = self.backend.capacity() or 0
        want = workspace or modes.auto_headroom(cap)
        budget = min((b for b in (self._budget(e), keep) if b is not None), default=None)
        target = min(e.bytes, budget) if budget is not None else e.bytes

        def room() -> int:
            free = self.backend.free(self._gpu_used()) or 0
            r = free + self._streamed(e) - want - modes.reserve(cap)
            return max(0, min(r, budget) if budget is not None else r)

        while room() < target:
            victim = self._lru(lambda o: o is not e and o.pins == 0 and self._holds_gpu(o), kept=False)
            if victim is None:
                break
            self._give(victim, lambda: target - room(), f"room for streaming {e.label}")
        return room()

    def _sequential(self, e: Entry, workspace: int = 0, keep: int | None = None) -> None:
        if e.tier == "gpu":
            self._move(e, "cpu", "sequential offload keeps the module on the CPU")
        available = self._planned[e.key] = self._stream_room(e, workspace, keep)
        try:
            if e.hooks is None:  # the first time: the parts of it that stay are moved to the card
                with self._loading():
                    self._stream(e, available)
            else:
                self._stream(e, available)
            if hasattr(e.hooks, "spare"):  # nothing once the call ran out of memory: what it had spare is not known any more
                free = self.backend.free(self._gpu_used()) or 0
                free += getattr(e.hooks, "beside", lambda: 0)()
                e.hooks.spare = 0 if keep is not None else max(0, free - (workspace or modes.auto_headroom(self.backend.capacity() or 0)))
        except Exception as exc:
            if isinstance(exc, MemoryError) or not is_out_of_memory(exc):  # a MemoryError is the host's
                raise
            raise ModelOutOfMemory(f"{e.label} does not fit the free memory of the graphics card, even streamed one part at a time") from exc

    def _stream(self, e: Entry, available: int) -> None:
        if e.hooks is None:
            if self._torch is None:  # a manager made with only a backend (SimulatedBackend checks)
                import torch

                self._torch = torch
            e.hooks = self.group_offload_hook(self._torch, e.module, self.backend.device, "cpu", available=available)
            if hasattr(e.hooks, "grow_by"):
                e.hooks.grow_by = GROW_BLOCKS
            self._dirty = True
            log.info("streaming on for %s: %s", e.label, getattr(e.hooks, "describe", lambda: "")())
        elif hasattr(e.hooks, "replan"):
            e.hooks.replan(available)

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
        self._knobs.pop(e.key, None)
        self._dirty = True
        log.info("unloaded %s (%d MB, %s): %s", e.label, e.bytes // _MB, e.tier, reason)

    def unload(self, key: str) -> None:
        """Drop one model (kept-loaded ones too: this is an explicit request); one in use stays."""
        with self._lock:
            e = self._entries.get(key)
            if e is not None and e.pins:
                log.warning("not unloading %s: it is in use", e.label)
            elif e is not None:
                self._drop(e, "requested")
            else:
                self._release_held("requested", key)
        self._free_memory()
        self._notify()

    def unload_all(self) -> None:
        with self._lock:
            for e in [e for e in self._entries.values() if not e.pins]:
                self._drop(e, "unload all models")
            self._release_held("unload all models")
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
                for e in [e for e in idle if self._holds_gpu(e)]:
                    self._evict(e, "free VRAM (offload)")
            elif mode == "unload":
                for e in idle:
                    self._drop(e, "free VRAM (unload)")
            elif mode == "trim":
                self._trim(int(target_free or 0))
            else:
                raise g.UserError(f"free_vram mode must be offload, unload or trim, got {mode!r}")
            self._release_held(f"free VRAM ({mode})")
            self._free_memory()
            self._enforce_ram()
            self._dirty = True
        self._notify()

    def yield_card(self, keep_ram: int) -> None:
        """A run takes the card: the assistant's models leave it. They stay in RAM while `keep_ram` bytes remain available beside them,
        else they go to the mmap tier and the next step reads their file again."""
        with self._lock:
            for e in [e for e in self._entries.values() if e.assistant and not e.pins and e.tier != "mmap"]:
                comes_to_ram = e.bytes if e.tier == "gpu" else 0
                if e.loader is not None and self._available_ram() - comes_to_ram < keep_ram:
                    self._move(e, "mmap", f"a run takes the card, and {_size(keep_ram)} of system memory are kept free beside it")
                elif self._holds_gpu(e):
                    self._evict(e, "a run takes the card")
            self._free_memory()
            self._enforce_ram()
            self._dirty = True
        self._notify()

    def host_copies(self, module: Any) -> dict[tuple[int, str], Any]:
        """The CPU tensors the weights of `module` on the accelerator were copied from (`offload.host_copies`)."""
        return offload.host_copies(module)

    def trim(self, target_free: int) -> None:
        """Offload the least recently used unpinned accelerator entries until `target_free` bytes are free
        (the scheduler's estimate before a task; kept-loaded models stay)."""
        with self._lock:
            self._trim(target_free)
            self._free_memory()
            self._enforce_ram()
        self._notify()

    def _trim(self, target_free: int, keep: tuple[Entry, ...] = ()) -> None:
        while (free := self.backend.free(self._gpu_used())) is not None and free < target_free:
            victim = self._lru(lambda e: self._holds_gpu(e) and e not in keep, kept=False)
            if victim is None:
                log.info("trim: %d MB short of %d MB free; the rest is in use or kept loaded", (target_free - free) // _MB, target_free // _MB)
                break
            self._give(victim, lambda: target_free - (self.backend.free(self._gpu_used()) or 0), f"trim to {target_free // _MB} MB free")

    def prefetch(self, descriptor: dict[str, Any], tier: str) -> None:
        """Warm the model a descriptor names into `tier` (cpu by default) through its registered loader."""
        handle = g.ModelHandle(descriptor=descriptor, key=str(descriptor.get("key") or descriptor.get("name") or ""), arch=str(descriptor.get("arch") or ""))
        if not handle.key:
            raise g.UserError("a prefetch descriptor needs a key")
        e = self.materialize(handle)
        if tier != "cpu":
            self.offload(e.key, tier if tier == "mmap" or self.backend.accelerated else "cpu")

    # -- OOM, state --

    def oom_report(self, entries: tuple[Entry, ...], level: str | None) -> str:
        """What was where when memory ran out: the text attached to the error as a note."""
        info = self.backend.mem_info(self._gpu_used())
        lines = [f"memory report: mode {self._mode}{' (escalated retry)' if self._escalate else ''}, level {level}, "
                 f"backend {self.backend.name}" + (f", {info.free // _MB} of {info.total // _MB} MB free" if info else ""),
                 "in this call: " + ", ".join(f"{e.label} ({e.bytes // _MB} MB, {e.tier})" for e in entries)]
        lines += [f"  {e.label}: {e.tier}, {e.bytes // _MB} MB, {'pinned' if e.pins else 'unpinned'}, {e.residency}"
                  + (f", streamed ({self._streamed(e) // _MB} MB on the accelerator: {e.hooks.describe()})" if e.hooks is not None else "")
                  for e in self._entries.values()]
        if pinned := self.backend.pinned_host_bytes():
            lines.append(f"pinned host memory: {pinned // _MB} MB")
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
        ram.give_back()

    def state(self) -> p.ModelState:
        with self._lock:
            now = time.monotonic()
            entries = [p.ModelEntryState(key=e.key, label=e.label, arch=e.arch, bytes=e.bytes, tier=e.tier, pinned=e.pins > 0,
                                         last_used_ms=int((now - e.last_used) * 1000), residency=e.residency, assistant=e.assistant)
                       for e in sorted(self._entries.values(), key=lambda e: e.last_used)]
            # What plugins keep outside any model counts too, while it is held (the memory card lists it, Unload All drops it).
            entries += [p.ModelEntryState(key=h.key, label=h.label, arch=None, bytes=n, tier="cpu", pinned=False, last_used_ms=0, residency="auto")
                        for h in held_caches() if (n := self._held_size(h))]
            return p.ModelState(entries=entries, vram=self.backend.mem_info(self._gpu_used()), ram=system.ram_info(),
                                pinned_host_bytes=self.backend.pinned_host_bytes() or None)


def _policy(offload_name: str | None) -> str | None:
    if offload_name is None:
        return None
    if offload_name not in ("whole", "sequential", "none"):
        raise g.UserError(f"offload must be whole, sequential or none, got {offload_name!r}")
    return offload_name
