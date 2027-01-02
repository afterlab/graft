"""Weight streaming for `sequential_offload`, and whole-module moves that read weight files directly.

`BlockStreamer` (the manager's group-offload hook, `install`) keeps a module on the CPU and runs it on the accelerator a
block at a time, with partial residency:

- **Blocks** are the children of the module's large `ModuleList` / `Sequential` stacks (several stacks, in registration
  order: FLUX's double then single blocks); a module without stacks is split into its direct children. Everything
  outside the blocks, tensors under 64 KB and tensors shared between blocks stay on the accelerator ("rest").
- **Residency.** Given the bytes the entry may hold (`available`), the plan keeps the rest, the in-flight buffer and as
  many whole blocks as fit resident. The in-flight buffer is `depth + 1` device slots of the largest block (the block
  running plus the next `depth` being copied in) plus the largest dequant/cast output of one layer (the scratch a
  `CastLinear`, `QuantLinear` or GGUF linear allocates while the block runs). Resident blocks are chosen spread over
  the model in bit-reversed order, so every streamed block has resident compute around it to hide its copy behind.
  `replan` re-sizes the plan on every use (another program may hold more or less of the card now): blocks that stay are
  not touched, and it grows only by `grow_by` blocks or more (the manager's: two, so that it does not swing between two sizes). `shrink` gives a
  part of the card back between two uses, in whole blocks.
- **Patches.** A patch that writes weights in place and can write them again says so with a function in the module's
  `__dict__` (`TAKE_BACK`): a tensor it wrote goes back to its file when it leaves the card. Without one, what was
  written is copied to RAM. Tensors a patch brings for the block that arrives come from page-locked memory (`pack`).
- **Streaming.** A block's tensors are packed into one byte layout. A copy job fills a pinned host slot with it: byte
  ranges of the weight file read by a thread pool (`os.preadv`) when the tensor is a clean memory-mapped view of a file
  (no page of it was written since it was mapped, checked in `/proc/self/pagemap`; Linux), else a copy of the CPU
  tensor. One H2D copy on a copy stream then moves the slot into a device slot, and an event marks it done. The block's
  forward pre-hook makes the compute stream wait for that event, binds views of the device slot as the block's tensors
  and runs the `on_upload` callbacks (per-block patches such as a LoRA delta: they run on the compute stream, after the
  copy). Decode and cast happen in the layers' forward, also on the compute stream. The forward hook binds the CPU
  tensors back and records an event; a device slot is overwritten only after the copy stream waited for that event,
  and a host slot is refilled only after the event of its last H2D copy completed. While block i runs the next
  `depth` streamed blocks are copied in (wrapping around to the first ones, for the next step). No allocation happens
  on the copy stream: slots are allocated once per plan.
- **Pinned memory.** The host ring is 2 or 3 slots of the largest block, page-locked with `cudaHostRegister` (an exact
  size; torch's pinned allocator rounds up to a power of two). The process-wide pinned total is capped
  (`pinned_cap`): without disk swap (zram does not count) pinned pages can never leave RAM, so the cap is 90 % of RAM
  minus what disk swap does not cover of 16 GiB; on Windows 45 % of RAM. Past the cap the ring stays pageable (correct,
  slower).

`to_device` / `to_host` are the whole-module moves of `TorchBackend`. `to_device` reads file-backed tensors the same
way (thread pool, a small pinned chunk ring, copies overlapped with the reads) and remembers those CPU tensors and a
device-side digest of each copy. `to_host` frees the device copy and binds the file tensor again when the digest is
unchanged and the file tensor is still what the copy was made from (no D2H copy, no anonymous RAM); a weight changed on the
device (a LoRA merged in place, any other patch) or a tensor that is not file-backed is copied back as before.

Which tensors are a file's, Linux says in `/proc/self/maps`. Elsewhere (Windows, macOS) it is known from the moment a file is
opened: `remember_files` notes the address, size and path of every file torch maps, which is how safetensors opens its files
too. Whether the file tensor still holds the same is told by its pages on Linux, elsewhere by its own digest against that of
the copy (it is read through, not copied). A file that was written since it was opened is trusted nowhere.

On a CPU-only machine (`onload` = cpu; the `SimulatedBackend` checks) the same code runs without streams or pinning:
data still goes file / CPU tensor -> host slot -> device slot -> views, synchronously.
"""

from __future__ import annotations

import bisect
import logging
import os
import sys
import threading
import weakref
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import Any, Callable

from graft.memory import mark_streamed

log = logging.getLogger("graft.models")

SMALL = 64 << 10  # tensors under this stay resident
STACK_SHARE = 0.05  # a stack with a smaller part of the module's bytes is not split into blocks
_ALIGN = 512  # byte alignment of tensors inside a packed block
_PIECE = 16 << 20  # read granularity of the thread pool
_CHUNK = 32 << 20  # pinned chunk of the whole-module loader
_CHUNKS = 4
_GIB = 1 << 30
_LOCKED_PAGE = 4096
# In the `__dict__` of a module, `fn(submodule, tensor name)`: the CPU tensor from before a patch wrote this one in place, and the patch counts
# as taken off there; None for a tensor no patch has a record of.
TAKE_BACK = "_graft_take_back"

# -- pinned memory -------------------------------------------------------------------------------------------------


def disk_swap_bytes(text: str | None = None) -> int:
    """Disk swap from /proc/swaps (zram devices excluded: they live in RAM). 0 where the file does not exist."""
    if text is None:
        try:
            with open("/proc/swaps", encoding="ascii") as f:
                text = f.read()
        except OSError:
            return 0
    total = 0
    for line in text.splitlines()[1:]:
        cols = line.split()
        if len(cols) >= 3 and "zram" not in cols[0]:
            try:
                total += int(cols[2]) * 1024
            except ValueError:
                continue
    return total


def pinned_cap(ram: int, swap: int, *, windows: bool = False) -> int:
    """The most host memory the process may hold page-locked: 45 % of RAM on Windows; elsewhere 90 % of RAM minus what
    disk swap does not cover of 16 GiB (a box without swap keeps at least 16 GiB unpinned for everything else)."""
    if windows:
        return int(ram * 0.45)
    return max(0, int(ram * 0.9) - max(0, 16 * _GIB - swap))


def _ram_total() -> int:
    from graft_worker.system import ram_info

    return int(ram_info().total)


class _Pinned:
    """Process-wide count of page-locked bytes this module registered, against `pinned_cap`."""

    def __init__(self) -> None:
        self.used = 0
        self._cap: int | None = None
        self._lock = threading.Lock()
        self.warned = False

    def cap(self) -> int:
        if self._cap is None:
            self._cap = pinned_cap(_ram_total(), disk_swap_bytes(), windows=sys.platform == "win32")
        return self._cap

    def take(self, n: int) -> bool:
        with self._lock:
            if self.used + n > self.cap():
                if not self.warned:
                    log.warning("pinned host memory capped at %d MB (%d MB in use): staging buffers stay pageable", self.cap() >> 20, self.used >> 20)
                    self.warned = True
                return False
            self.used += n
            return True

    def give(self, n: int) -> None:
        with self._lock:
            self.used = max(0, self.used - n)


PINNED = _Pinned()


def _clear_cuda_error(torch: Any) -> None:
    """Reset CUDA's last error after a failed cudaHostRegister (torch's next launch check would report it otherwise).
    torch binds no cudaGetLastError, so the runtime library this process loaded is called through ctypes."""
    import ctypes
    import glob

    names: list[str] = []
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as f:
            names = sorted({line.split()[-1] for line in f if "libcudart" in line})
    except OSError:
        pass
    names += glob.glob(os.path.join(os.path.dirname(torch.__file__), "lib", "cudart64*.dll"))
    for name in names:
        try:
            ctypes.CDLL(name).cudaGetLastError()
            return
        except (OSError, AttributeError):
            continue
    log.warning("could not clear the CUDA error of a failed host-register (no CUDA runtime library found)")


class HostBuffer:
    """A host byte buffer, page-locked with cudaHostRegister when `pin` and the cap allows (else pageable)."""

    def __init__(self, torch: Any, nbytes: int, *, pin: bool, t: Any = None) -> None:
        self.t = torch.empty(max(1, nbytes), dtype=torch.uint8) if t is None else t
        self.nbytes = nbytes
        self.pinned = False
        self._torch = torch
        if pin and nbytes and PINNED.take(nbytes):
            rt = torch.cuda.cudart()
            err = rt.cudaHostRegister(self.t.data_ptr(), nbytes, 0)
            if int(getattr(err, "value", err)) == 0:
                self.pinned = True
            else:
                _clear_cuda_error(torch)
                PINNED.give(nbytes)
                log.warning("could not page-lock %d MB of host memory (CUDA error %s): staging stays pageable", nbytes >> 20, err)

    def close(self) -> None:
        if self.pinned:
            self._torch.cuda.cudart().cudaHostUnregister(self.t.data_ptr())
            PINNED.give(self.nbytes)
            self.pinned = False


class Packed:
    """Copies of CPU tensors in one page-locked buffer: they go to the card without holding up the thread. Its pages are its own (a page
    cannot be locked twice). Past the cap the tensors stay as they are. Without CUDA the buffer is pageable, as the ring is."""

    def __init__(self, torch: Any, tensors: list[Any], *, cuda: bool) -> None:
        offsets, n = [], 0
        for t in tensors:
            offsets.append(n)
            n = _aligned(n + _nbytes(t))
        size = max(1, (n + _LOCKED_PAGE - 1) // _LOCKED_PAGE) * _LOCKED_PAGE
        raw = torch.empty(size + _LOCKED_PAGE, dtype=torch.uint8)
        start = -raw.data_ptr() % _LOCKED_PAGE
        self._torch = torch
        self.buffer = HostBuffer(torch, size, pin=cuda, t=raw[start : start + size])
        self.pinned = self.buffer.pinned
        self.tensors = list(tensors)
        if self.pinned or not cuda:
            self.tensors = [_view(torch, self.buffer.t, off, t) for off, t in zip(offsets, tensors)]
            for mine, t in zip(self.tensors, tensors):
                mine.copy_(t)

    def close(self) -> None:
        if self.pinned:
            self._torch.cuda.synchronize()  # a copy from it may still be under way
            self.buffer.close()
            self.pinned = False


# -- file ranges ---------------------------------------------------------------------------------------------------

_POOL: ThreadPoolExecutor | None = None
_POOL_LOCK = threading.Lock()


def _pool() -> ThreadPoolExecutor:
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = ThreadPoolExecutor(max_workers=max(2, min(8, os.cpu_count() or 4)), thread_name_prefix="graft-read")
        return _POOL


class _Mapping:
    """A file torch mapped: its addresses, for as long as a tensor of it lives, and the file as it was then."""

    __slots__ = ("path", "start", "end", "file", "storage")

    def __init__(self, path: str, storage: Any) -> None:
        from torch.multiprocessing.reductions import StorageWeakRef

        self.path, self.file = os.path.abspath(path), _stamp(path)
        self.start = storage.data_ptr()
        self.end = self.start + storage.nbytes()
        self.storage = StorageWeakRef(storage)  # the storages of its tensors hold it, so its addresses stay its own until they are gone

    def rewritten(self) -> bool:
        """Whether the file itself was written since (one that was put in its place leaves the mapping as it is)."""
        now = _stamp(self.path)
        return now is not None and self.file is not None and now[0] == self.file[0] and now != self.file


def _stamp(path: str) -> tuple[tuple[int, int], int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino), st.st_size, st.st_mtime_ns


_MAPPINGS: list[_Mapping] = []
_MAPPINGS_LOCK = threading.Lock()


def remember_files(torch: Any) -> None:
    """Note every file that torch maps privately from now on (`safe_open`, `load_file` and `torch.load(mmap=True)` all do it with
    `UntypedStorage.from_file`)."""
    opened = torch.UntypedStorage.from_file
    if getattr(opened, "_graft_remembers", False):
        return

    def from_file(*args: Any, **kwargs: Any) -> Any:
        storage = opened(*args, **kwargs)
        path = args[0] if args else kwargs.get("filename")
        if path is not None and not (args[1] if len(args) > 1 else kwargs.get("shared", False)):
            with _MAPPINGS_LOCK:
                _MAPPINGS[:] = [m for m in _MAPPINGS if not m.storage.expired()] + [_Mapping(os.fspath(path), storage)]
        return storage

    from_file._graft_remembers = True
    torch.UntypedStorage.from_file = staticmethod(from_file)


def _mapping_of(ptr: int, n: int) -> _Mapping | None:
    with _MAPPINGS_LOCK:
        return next((m for m in _MAPPINGS if m.start <= ptr and ptr + n <= m.end and not m.storage.expired()), None)


class FileMap:
    """Which CPU tensors are memory-mapped views of a weight file, and whether their pages are still the file's (Linux:
    /proc/self/maps and /proc/self/pagemap; elsewhere what `remember_files` noted, and no page is known to be clean)."""

    def __init__(self) -> None:
        self._starts: list[int] = []
        self._maps: list[tuple[int, int, int, str]] = []  # start, end, file offset, path
        self._fds: dict[str, int] = {}
        self._lock = threading.Lock()
        self.enabled = sys.platform.startswith("linux") and hasattr(os, "preadv")
        self._page = os.sysconf("SC_PAGE_SIZE") if self.enabled else 4096
        self.refresh()

    def refresh(self) -> None:
        if not self.enabled:
            return
        maps = []
        try:
            with open("/proc/self/maps", encoding="utf-8", errors="replace") as f:
                for line in f:
                    cols = line.split(maxsplit=5)
                    if len(cols) < 6 or not cols[5].startswith("/") or cols[5].rstrip().endswith("(deleted)") or "r" not in cols[1]:
                        continue
                    lo, hi = (int(x, 16) for x in cols[0].split("-"))
                    maps.append((lo, hi, int(cols[2], 16), cols[5].rstrip("\n")))
        except OSError:
            self.enabled = False
            return
        maps.sort()
        self._maps, self._starts = maps, [m[0] for m in maps]

    def locate(self, t: Any) -> tuple[str, int] | None:
        """(path, file offset) of a contiguous CPU tensor that is a view of a mapped file, else None."""
        if t.device.type != "cpu" or not t.is_contiguous():
            return None
        ptr, n = t.data_ptr(), t.numel() * t.element_size()
        if not self.enabled:
            m = _mapping_of(ptr, n) if n else None
            return None if m is None else (m.path, ptr - m.start)
        i = bisect.bisect_right(self._starts, ptr) - 1
        if i < 0 or n == 0:
            return None
        lo, hi, off, path = self._maps[i]
        return (path, ptr - lo + off) if ptr + n <= hi else None

    def clean(self, ptr: int, n: int) -> bool:
        """No page of [ptr, ptr+n) was written since it was mapped (a written private page is anonymous). False where it is not known."""
        if not self.enabled:
            return False
        first, last = ptr // self._page, (ptr + n - 1) // self._page
        try:
            with open("/proc/self/pagemap", "rb") as f:
                f.seek(first * 8)
                raw = f.read((last - first + 1) * 8)
        except OSError:
            return False
        import numpy as np

        v = np.frombuffer(raw, dtype=np.uint64)
        present = (v >> np.uint64(63)) & np.uint64(1)
        filepage = (v >> np.uint64(61)) & np.uint64(1)
        return not bool((present & (filepage ^ np.uint64(1))).any())

    def rewritten(self, t: Any) -> bool:
        """Whether `t` is a view of a file that was written since it was opened: what it holds now is not what was read."""
        m = _mapping_of(t.data_ptr(), _nbytes(t))
        return m is not None and m.rewritten()

    def unchanged(self, torch: Any, t: Any, digest: Any) -> bool:
        """Whether the file tensor `t` still holds what a copy with `digest` was made from."""
        if self.rewritten(t):
            return False
        return self.clean(t.data_ptr(), _nbytes(t)) if self.enabled else int(_digest(torch, t)) == int(digest)

    def fd(self, path: str) -> int:
        with self._lock:
            if path not in self._fds:
                self._fds[path] = os.open(path, os.O_RDONLY)
            return self._fds[path]

    def close(self) -> None:
        with self._lock:
            for fd in self._fds.values():
                os.close(fd)
            self._fds.clear()


def _flat(torch: Any, t: Any) -> Any:
    """The bytes of a tensor as a flat uint8 tensor (plain class: GGUF parameters keep no torch-function wrapper)."""
    t = t.detach()
    if type(t) is not torch.Tensor:
        t = t.as_subclass(torch.Tensor)
    return t.contiguous().reshape(-1).view(torch.uint8)


def _pread(fd: int, dst: Any, offset: int) -> None:
    import numpy as np

    view = memoryview(dst.numpy()).cast("B") if dst.numel() else memoryview(np.empty(0, np.uint8))
    done = 0
    while done < len(view):
        got = os.preadv(fd, [view[done:]], offset + done)
        if got <= 0:
            raise OSError(f"short read at offset {offset + done}")
        done += got


class _Source:
    """Where a tensor's bytes come from: a clean file range, or the CPU tensor itself."""

    __slots__ = ("tensor", "nbytes", "where")

    def __init__(self, tensor: Any, files: FileMap) -> None:
        self.tensor = tensor
        self.nbytes = tensor.numel() * tensor.element_size()
        self.where = files.locate(tensor)

    def fill(self, torch: Any, files: FileMap, dst: Any, a: int = 0, b: int | None = None) -> bool:
        """Write bytes [a, b) into `dst` (uint8, b - a long); True when they were read from the file. Runs on pool
        threads: inference mode, since tensors made by a node (in inference mode) may only be written in it."""
        b = self.nbytes if b is None else b
        with torch.inference_mode():
            if self.where is not None and files.clean(self.tensor.data_ptr() + a, b - a):
                path, off = self.where
                _pread(files.fd(path), dst, off + a)
                return True
            dst.copy_(_flat(torch, self.tensor)[a:b])
            return False


def _fill_many(torch: Any, files: FileMap, jobs: list[tuple[_Source, Any, int, int]], pool: bool) -> int:
    """Run (source, dst, a, b) fills, split into pieces on the thread pool; returns the bytes read from files."""
    pieces = []
    for src, dst, a, b in jobs:
        for s in range(a, b, _PIECE):
            e = min(b, s + _PIECE)
            pieces.append((src, dst[s - a : e - a], s, e))
    if not pool or len(pieces) <= 1:
        return sum(e - s for src, dst, s, e in pieces if src.fill(torch, files, dst, s, e))
    futures = [_pool().submit(src.fill, torch, files, dst, s, e) for src, dst, s, e in pieces]
    return sum(e - s for f, (_, _, s, e) in zip(futures, pieces) if f.result())


# -- tensors of a module -------------------------------------------------------------------------------------------


class Ref:
    """One parameter or buffer slot of a module. It holds its module weakly: what `to_device` keeps for a module
    (`_HOST`, keyed weakly by the module) must not keep the module, and the device copies it holds, alive once the
    model manager has dropped it (a module with its own tensors at the top, such as ACE Flash's DiT, was never freed)."""

    __slots__ = ("_owner", "name", "param")

    def __init__(self, owner: Any, name: str, param: bool) -> None:
        self._owner, self.name, self.param = weakref.ref(owner), name, param

    @property
    def owner(self) -> Any:
        owner = self._owner()
        if owner is None:
            raise ReferenceError(f"the module that held {self.name} is gone")
        return owner

    def get(self) -> Any:
        return (self.owner._parameters if self.param else self.owner._buffers)[self.name]

    def _fit(self, t: Any) -> Any:
        """`t` as this parameter can hold it. A parameter made in inference mode (every node loads in it) has no version counter, and torch stops
        the next use of it once it holds a tensor made outside, as commands, prefetches and retries make them: it gets an inference tensor
        on the same memory. A parameter made outside takes both kinds."""
        if t.is_inference() or not self.get().is_inference():
            return t
        import torch

        with torch.inference_mode():
            return torch.empty(0, dtype=t.dtype, device=t.device).set_(t.untyped_storage(), t.storage_offset(), t.shape, t.stride())

    def bind(self, t: Any) -> None:
        if self.param:
            self.owner._parameters[self.name].data = self._fit(t)
        else:
            self.owner._buffers[self.name] = t


def tensor_refs(module: Any) -> list[tuple[Ref, int, Any]]:
    """Every parameter and buffer slot under `module`: (slot, identity of the parameter or buffer object, its data). A
    tensor held by several slots is listed once per slot with the same identity (callers dedupe by it). The data of a
    parameter is `p.data`, an alias that keeps the current storage when the parameter is bound to another one."""
    out = []
    for sub in module.modules():
        for name, t in sub._parameters.items():
            if t is not None:
                out.append((Ref(sub, name, True), id(t), t.data))
        for name, t in sub._buffers.items():
            if t is not None:
                out.append((Ref(sub, name, False), id(t), t))
    return out


def _nbytes(t: Any) -> int:
    return t.numel() * t.element_size()


def _aligned(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


def _view(torch: Any, buf: Any, off: int, t: Any) -> Any:
    n = _nbytes(t)
    return buf.narrow(0, off, n).view(t.dtype).view(t.shape) if n else torch.empty(t.shape, dtype=t.dtype, device=buf.device)


# -- staged copies and whole-module moves ------------------------------------------------------------------------

_HOST: "weakref.WeakKeyDictionary[Any, list[Held]]" = weakref.WeakKeyDictionary()
_STAGER: dict[str, Any] = {}
_STAGER_LOCK = threading.Lock()


def host_copies(module: Any) -> dict[tuple[int, str], Any]:
    """(id of the submodule, tensor name) -> the CPU tensor its device copy came from, for what `to_device` remembers of `module`."""
    return {(id(h.ref.owner), h.ref.name): h.cpu for h in _HOST.get(module, ())}


_DIGEST_SLICE = 1 << 22  # words per partial sum: the int64 upcast of a slice is 32 MB, never one of the whole tensor


def _digest(torch: Any, t: Any) -> Any:
    """A device-side checksum of a tensor's bytes (int64 sum of its 32-bit words): changes when a patch writes it.
    Summed in slices, since an int64 sum first casts its input to int64 (eight bytes per word of a whole weight)."""
    flat = _flat(torch, t)
    if flat.numel() % 4 == 0 and flat.numel():
        flat = flat.view(torch.int32)
    n = flat.numel()
    if n <= _DIGEST_SLICE:
        return flat.sum(dtype=torch.int64)
    total = torch.zeros((), dtype=torch.int64, device=flat.device)
    for a in range(0, n, _DIGEST_SLICE):
        total += flat[a : a + _DIGEST_SLICE].sum(dtype=torch.int64)
    return total


def staged_copy(torch: Any, files: FileMap, items: list[tuple["_Source", Any]], check: Callable[[], None] = lambda: None) -> tuple[int, int]:
    """Copy each source's bytes into its flat uint8 destination. To CUDA: through a ring of pinned chunks, the thread
    pool reading chunk n + 1.. while chunk n is copied on a copy stream (the current stream waits for it at the end);
    on the CPU: straight in. The copy stream first waits for the current stream: the destinations were allocated on it,
    so their memory may still be in use by its queued work (a buffer freed a moment ago, its kernels not yet run), and
    a copy that does not wait is overwritten by them. `check` comes between the chunks and may raise to end it. Returns (bytes read from
    files, bytes copied from CPU tensors)."""
    if not items:
        return 0, 0
    if items[0][1].device.type != "cuda":
        got = _fill_many(torch, files, [(src, out, 0, src.nbytes) for src, out in items], pool=True)
        return got, sum(src.nbytes for src, _o in items) - got
    with _STAGER_LOCK:
        if "ring" not in _STAGER:
            _STAGER["ring"] = [HostBuffer(torch, _CHUNK, pin=True) for _ in range(_CHUNKS)]
            _STAGER["events"] = [None] * _CHUNKS
            _STAGER["stream"] = torch.cuda.Stream()
        ring, events, stream = _STAGER["ring"], _STAGER["events"], _STAGER["stream"]
        stream.wait_stream(torch.cuda.current_stream(items[0][1].device))  # the destinations' memory is free there
        pending: deque = deque()
        counts = [0, 0]
        slot = 0

        def flush() -> None:
            fut, i, dst, n = pending.popleft()
            counts[0 if fut.result() else 1] += n
            with torch.cuda.stream(stream):
                dst.copy_(ring[i].t[:n], non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(stream)
            events[i] = ev

        try:
            for src, out in items:
                for a in range(0, src.nbytes, _CHUNK):
                    check()
                    b = min(src.nbytes, a + _CHUNK)
                    if len(pending) >= _CHUNKS - 1:
                        flush()
                    if events[slot] is not None:
                        events[slot].synchronize()  # the chunk's last H2D copy is done: it may be refilled
                        events[slot] = None
                    pending.append((_pool().submit(src.fill, torch, files, ring[slot].t[: b - a], a, b), slot, out[a:b], b - a))
                    slot = (slot + 1) % _CHUNKS
            while pending:
                flush()
        except BaseException:
            wait([p[0] for p in pending])  # nobody writes into the chunks any more, nor the card into memory that is free after this
            stream.synchronize()
            raise
        torch.cuda.current_stream(out.device).wait_stream(stream)
        return counts[0], counts[1]


class Held:
    """A tensor placed on the device by this module: its slot, the CPU tensor it came from, the device copy and the
    copy's digest when it arrived; `ties`: the other slots that hold the same tensor."""

    __slots__ = ("ref", "cpu", "dev", "digest", "ties")

    def __init__(self, ref: Ref, cpu: Any, dev: Any, digest: Any) -> None:
        self.ref, self.cpu, self.dev, self.digest = ref, cpu, dev, digest
        self.ties: list[Ref] = []

    def bind(self, t: Any) -> None:
        """`t` in every slot that still holds the device copy."""
        for ref in (self.ref, *self.ties):
            if ref.get().data_ptr() == self.dev.data_ptr():
                ref.bind(t)


def place(torch: Any, refs: list[tuple[Ref, int, Any]], device: Any, files: FileMap, *, digests: bool = True,
          check: Callable[[], None] = lambda: None) -> tuple[list[Held], dict[str, int]]:
    """Put CPU tensors on `device` (small ones directly, the rest by `staged_copy`), bind them, and return what was
    held (with digests unless `digests` is False), plus byte counts (`file`, `copied`, `small`). All or nothing: when the
    device runs out of memory or `check` raises, the module still has its CPU tensors, not device buffers nothing was copied into."""
    seen: dict[int, Any] = {}
    first: dict[int, Held] = {}
    held: list[Held] = []
    bound: list[tuple[Ref, int]] = []
    big: list[tuple[_Source, Any]] = []
    stats = {"file": 0, "copied": 0, "small": 0}
    for ref, ident, t in refs:
        if t.is_meta or t.device.type != "cpu":
            continue
        if ident not in seen:
            check()
            if _nbytes(t) < SMALL or t.is_complex():
                seen[ident] = t.detach().to(device)
                stats["small"] += _nbytes(t)
            else:
                seen[ident] = torch.empty(t.shape, dtype=t.dtype, device=device)
                big.append((_Source(t, files), _flat(torch, seen[ident])))
            held.append(Held(ref, t, seen[ident], None))
            first[ident] = held[-1]
        else:
            first[ident].ties.append(ref)
        bound.append((ref, ident))
    stats["file"], stats["copied"] = staged_copy(torch, files, big, check)
    for h in held if digests else ():
        h.digest = _digest(torch, h.dev)
    for ref, ident in bound:
        ref.bind(seen[ident])
    return held, stats


def _same(torch: Any, items: list[Any], digests: Callable[[], tuple[list[Any], list[Any]]]) -> list[bool]:
    """Per item: whether its digests now and then are equal. On a card so full that they cannot be compared none is: what is not known to be
    unchanged is copied back, and that takes no memory of the card."""
    if not items:
        return []
    try:
        now, then = digests()
        return (torch.stack(now) == torch.stack(then)).tolist()
    except torch.OutOfMemoryError:
        return [False] * len(items)


def changed(torch: Any, held: list[Held]) -> list[bool]:
    """Per held tensor: whether its device copy was written since it arrived (or the slot holds another tensor now)."""
    same = _same(torch, held, lambda: ([_digest(torch, h.dev) for h in held], [h.digest for h in held]))
    return [not ok or h.ref.get().data_ptr() != h.dev.data_ptr() for h, ok in zip(held, same)]


def release(torch: Any, held: list[Held], files: FileMap, take_back: Callable[[Any, str], Any] = lambda _owner, _name: None) -> dict[str, int]:
    """Undo `place`: an unchanged copy gets its CPU tensor back (no D2H copy) unless that is of a file written meanwhile,
    and so does one whose patch has a record (`TAKE_BACK`); any other changed one is copied back, so the change is kept."""
    stats = {"rebound": 0, "copied": 0}
    left = []
    for h in held:
        before = take_back(h.ref.owner, h.ref.name)
        if before is None:
            left.append(h)
            continue
        h.bind(before)
        h.ref.bind(before)  # also where the patch had bound a tensor of its own
        h.cpu = before
        stats["rebound"] += _nbytes(before)
    for h, dirty in zip(left, changed(torch, left)):
        if h.ref.get().data_ptr() != h.dev.data_ptr():
            continue  # someone bound another tensor meanwhile: leave it
        if dirty or files.rewritten(h.cpu):
            h.cpu = h.dev.detach().to("cpu")
            stats["copied"] += _nbytes(h.cpu)
        else:
            stats["rebound"] += _nbytes(h.cpu)
        h.bind(h.cpu)
    return stats


def to_device(torch: Any, module: Any, device: Any, *, files: FileMap | None = None, check: Callable[[], None] = lambda: None) -> dict[str, int]:
    """Move every CPU tensor of `module` to `device` (`place`). Tensors read from a weight file are remembered, so
    `to_host` can bind the file tensor again. Returns byte counts (`file`, `copied`, `small`)."""
    files = files or FileMap()
    held, stats = place(torch, tensor_refs(module), device, files, digests=False, check=check)
    keep = [h for h in held if _nbytes(h.cpu) >= SMALL and files.locate(h.cpu) is not None]
    try:
        for h in keep:
            h.digest = _digest(torch, h.dev)  # anonymous CPU copies are dropped with `held`, as `module.to(device)` would
    except BaseException:  # out of memory: back as it was
        for h in held:
            h.ref.bind(h.cpu)
        raise
    if keep:
        _HOST[module] = keep
    else:
        _HOST.pop(module, None)
    return stats


def to_host(torch: Any, module: Any, *, files: FileMap | None = None) -> dict[str, int]:
    """Move every device tensor of `module` to the CPU. A tensor `to_device` read from a file gets that file tensor back
    when the device copy and the file tensor are unchanged (the GPU copy is just freed); everything else, a
    patched weight included, is copied. Returns byte counts (`rebound`, `copied`)."""
    files = files or FileMap()
    stats = {"rebound": 0, "copied": 0}
    kept = [h for h in _HOST.pop(module, []) if h.ref.get().data_ptr() == h.dev.data_ptr()]
    back: dict[tuple, Any] = {}
    for h, dirty in zip(kept, changed(torch, kept)):
        if dirty or not files.unchanged(torch, h.cpu, h.digest):
            cpu = h.dev.detach().to("cpu")
            stats["copied"] += _nbytes(cpu)
        else:
            cpu = h.cpu
            stats["rebound"] += _nbytes(cpu)
        back[(h.dev.data_ptr(), h.dev.dtype, tuple(h.dev.shape))] = cpu
        h.ref.bind(cpu)
    for ref, _ident, t in tensor_refs(module):
        if t.is_meta or t.device.type == "cpu":
            continue
        key = (t.data_ptr(), t.dtype, tuple(t.shape))
        if key not in back:
            back[key] = t.detach().to("cpu")
            stats["copied"] += _nbytes(t)
        ref.bind(back[key])
    return stats


# -- planning ------------------------------------------------------------------------------------------------------


def spread(n: int) -> list[int]:
    """0..n-1 in bit-reversed order (0, n/2, n/4, 3n/4, ...): every prefix of it is spread evenly over the blocks."""
    bits = max(1, (n - 1).bit_length())
    return sorted(range(n), key=lambda i: int(format(i, f"0{bits}b")[::-1], 2))


def plan(sizes: list[int], scratch: int, rest: int, available: int, depth: int = 2, keep: frozenset[int] = frozenset()) -> tuple[list[int], int]:
    """(resident block indexes, device slots) for blocks of `sizes` bytes when the entry may hold `available` bytes.
    Held: the rest, the in-flight buffer (`slots` device slots of the largest block: the block running plus the next
    ones copied in, at most `depth` + 1, fewer when memory is short or few blocks stream, plus `scratch`) and as many
    whole blocks as fit, taken in `spread` order, those that are resident now (`keep`) first."""
    n = len(sizes)
    if n == 0 or rest + sum(sizes) <= available:
        return list(range(n)), 0
    largest = max(sizes)
    slots = depth + 1
    while slots > 1 and rest + slots * largest + scratch > available:
        slots -= 1
    resident: list[int] = []
    used = rest + scratch
    for i in sorted(spread(n), key=lambda i: i not in keep):
        streamed_after = n - len(resident) - 1
        if streamed_after >= 1 and used + sizes[i] + min(slots, streamed_after) * largest <= available:
            resident.append(i)
            used += sizes[i]
    return sorted(resident), min(slots, n - len(resident))


def _called(torch: Any, module: Any) -> list[Any]:
    """The modules under `module` whose forward runs when it is used: itself, or, without a forward of its own (a list, a
    holder of one or two encoders), those of its children."""
    if type(module).forward is torch.nn.Module.forward:
        return [b for c in module.children() for b in _called(torch, c)]
    return [module]


def _find_blocks(torch: Any, module: Any) -> list[Any]:
    """The children of the large module stacks (each holding at least 5 % of the bytes, none nested in another), in
    registration order; else the direct children that hold tensors (of the encoder itself when `module` only holds one);
    else the module itself."""
    nn = torch.nn
    size = lambda m: sum(_nbytes(t) for _r, _i, t in tensor_refs(m) if not t.is_meta)  # noqa: E731
    total = size(module) or 1
    stacks = [(name, m, size(m)) for name, m in module.named_modules() if isinstance(m, (nn.ModuleList, nn.Sequential)) and len(m) >= 2]
    chosen: list[tuple[str, Any]] = []
    for name, m, b in sorted(stacks, key=lambda s: -s[2]):
        if b < STACK_SHARE * total:
            break
        if not any(not c or not name or name.startswith(c + ".") or c.startswith(name + ".") for c, _m in chosen):
            chosen.append((name, m))
    if chosen:
        order = {name: i for i, (name, _m) in enumerate(module.named_modules())}
        return [blk for _name, m in sorted(chosen, key=lambda c: order[c[0]]) for item in m for blk in _called(torch, item)]
    used = [m for m in _called(torch, module) if tensor_refs(m)]
    if len(used) == 1:
        used = [m for c in used[0].children() for m in _called(torch, c) if tensor_refs(m)]
        if len(used) < 2:
            used = [m for m in _called(torch, module) if tensor_refs(m)]
    return used or [module]


def _scratch(torch: Any, block: Any) -> int:
    """The largest dense weight one layer of `block` materialises per call (cast or dequantised to its compute dtype), or
    what the layer reports itself (`scratch_bytes()`: a GGUF layer adds its decode's temporaries)."""
    best = 0
    for m in block.modules():
        own = getattr(m, "scratch_bytes", None)
        if callable(own):
            best = max(best, int(own()))
            continue
        dt = getattr(m, "compute_dtype", None)
        if isinstance(dt, torch.dtype) and hasattr(m, "in_features") and hasattr(m, "out_features"):
            best = max(best, int(m.in_features) * int(m.out_features) * torch.empty((), dtype=dt).element_size())
    return best


class _Block:
    __slots__ = ("index", "module", "refs", "sources", "offsets", "nbytes", "size", "scratch", "handles", "resident", "dev", "digests")

    def __init__(self, index: int, module: Any) -> None:
        self.index, self.module = index, module
        self.refs: list[tuple[Ref, Any]] = []  # (slot, CPU tensor)
        self.sources: list[_Source] = []  # per ref (a tensor bound to two slots of the block shares one)
        self.offsets: list[int] = []
        self.nbytes = 0  # packed bytes
        self.size = 0  # planning bytes
        self.scratch = 0
        self.handles: list[Any] = []
        self.resident = False
        self.dev: Any = None  # the device buffer of a resident block
        self.digests: Any = None


class BlockStreamer:
    """Partial residency with a copy stream and a pinned ring (module docstring). `available`: bytes this entry may
    hold on the accelerator (None: every block resident). `nbytes` sizes tensors for planning (checks scale it).
    `threaded`: copy jobs run on a helper thread (default with CUDA). `on_upload`: callbacks `fn(index, block)` run
    on the compute stream after a streamed block arrived, before its forward."""

    removable = True

    def __init__(self, torch: Any, module: Any, onload: Any, available: int | None = None, *, depth: int = 2,
                 nbytes: Callable[[Any], int] | None = None, threaded: bool | None = None, ring: int | None = None) -> None:
        self._t = torch
        self.module = module
        self.device = torch.device(onload)
        self.cuda = self.device.type == "cuda"
        self.depth = max(0, depth)
        self._size = nbytes or _nbytes
        self.files = FileMap()
        self.on_upload: list[Callable[[int, Any], None]] = []
        self.spare: int | None = None  # bytes free beside the plan and the call's need: what patches may keep there (None: not known)
        self.beside: Callable[[], int] = lambda: 0  # the bytes patches keep there now
        self.grow_by = 1  # the fewest blocks a new plan grows by: with room for less it stays as it is
        self._packs: list[Packed] = []
        self.stats = {"uploads": 0, "waited": 0, "prefetched": 0, "file_bytes": 0, "copied_bytes": 0, "ring_max_fill": 0}
        self._lock = threading.RLock()
        threaded = self.cuda if threaded is None else threaded
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="graft-stream") if threaded else None
        self._stream = torch.cuda.Stream(self.device) if self.cuda else None
        self._ring_n = ring
        self.blocks = [_Block(i, m) for i, m in enumerate(_find_blocks(torch, module))]
        rest = self._split()
        self.slot_bytes = max((b.nbytes for b in self.blocks), default=0)
        self.rest_size = sum(self._size(t) for _r, _i, t in rest if not t.is_meta)
        try:
            self._rest, _ = place(torch, rest, self.device, self.files)
        except BaseException:
            self.files.close()
            raise
        real = sum(b.nbytes for b in self.blocks) or 1
        self.scratch = int(max((b.scratch for b in self.blocks), default=0) * sum(b.size for b in self.blocks) / real)
        self.dev_slots: list[Any] = []
        self.host: list[HostBuffer] = []
        self._host_events: list[Any] = []
        self._host_next = 0
        self._dev_owner: list[int | None] = []
        self._dev_free: list[Any] = []
        self._dev_next = 0
        self._ready: dict[int, tuple[int, Future]] = {}  # block -> (device slot, its copy job: the copy-done event)
        self._bound: dict[int, int] = {}  # streamed block -> device slot its tensors are bound to now
        self._order: list[int] = []
        self._pos: dict[int, int] = {}
        for b in self.blocks:
            # First of the module's hooks: a weight-normed layer makes its weight from the streamed tensors in one of its own.
            b.handles.append(b.module.register_forward_pre_hook(lambda _m, _a, b=b: self._enter(b), prepend=True))
            b.handles.append(b.module.register_forward_hook(lambda _m, _a, _o, b=b: self._leave(b)))
        self.available: int | None = None
        self._planned: tuple[frozenset, int] | None = None
        try:
            self.replan(available)
        except BaseException:
            self._abandon()
            raise
        mark_streamed(module, self.device)

    def _abandon(self) -> None:
        """The card ran out of memory before anything ran: the module gets its CPU tensors back and the card its memory.
        Nothing was written there, so no copy is compared or brought back (that would need memory of the card again)."""
        for b in self.blocks:
            for h in b.handles:
                h.remove()
            b.handles.clear()
            self._unbind(b)
            b.dev, b.digests, b.resident = None, None, False
        for h in self._rest:
            h.ref.bind(h.cpu)
        self._rest = []
        self._free_slots()
        if self._worker is not None:
            self._worker.shutdown(wait=True)
        self.files.close()

    # -- layout --

    def _split(self) -> list[tuple[Ref, int, Any]]:
        """Pack each block's streamed tensors; returns the rest (outside blocks, small, shared or not on the CPU)."""
        per_block = [[x for x in tensor_refs(b.module) if not x[2].is_meta] for b in self.blocks]
        owners: dict[int, set[int]] = {}
        for b, refs in zip(self.blocks, per_block):
            for _r, ident, _t in refs:
                owners.setdefault(ident, set()).add(b.index)
        in_blocks = {id(m) for b in self.blocks for m in b.module.modules()}
        rest = [x for x in tensor_refs(self.module) if id(x[0].owner) not in in_blocks]
        rest_ids = {ident for _r, ident, _t in rest}
        for b, refs in zip(self.blocks, per_block):
            off = 0
            first: dict[int, int] = {}
            for r, ident, t in refs:
                if len(owners[ident]) > 1 or ident in rest_ids or _nbytes(t) < SMALL or t.device.type != "cpu" or t.is_complex():
                    rest.append((r, ident, t))
                    continue
                if ident in first:  # the same tensor in two slots of one block: one copy bound to both
                    k = first[ident]
                    b.refs.append((r, t))
                    b.sources.append(b.sources[k])
                    b.offsets.append(b.offsets[k])
                    continue
                first[ident] = len(b.refs)
                b.refs.append((r, t))
                b.sources.append(_Source(t, self.files))
                b.offsets.append(off)
                off = _aligned(off + _nbytes(t))
                b.size += self._size(t)
            b.nbytes = off
            b.scratch = _scratch(self._t, b.module)
        return rest

    def _unique(self, b: _Block) -> list[tuple[int, _Source, Any]]:
        """(index into refs, source, offset) once per distinct tensor of the block."""
        seen, out = set(), []
        for k, (src, off) in enumerate(zip(b.sources, b.offsets)):
            if id(src) not in seen:
                seen.add(id(src))
                out.append((k, src, off))
        return out

    # -- plan --

    def device_bytes(self) -> int:
        """Planning bytes held on the accelerator: the rest, the resident blocks, the device slots and what patches keep beside them."""
        return self._planned_bytes(self._resident(), len(self.dev_slots)) + self.beside()

    def _planned_bytes(self, resident: Any, slots: int) -> int:
        largest = max((b.size for b in self.blocks), default=0)
        return self.rest_size + sum(self.blocks[i].size for i in resident) + slots * largest

    def _resident(self) -> frozenset[int]:
        return frozenset(b.index for b in self.blocks if b.resident)

    @property
    def least(self) -> bool:
        """Whether this is the smallest plan: no block stays, one at a time comes in."""
        return len(self.dev_slots) <= 1 and not any(b.resident for b in self.blocks)

    def pinned_bytes(self) -> int:
        return sum(h.nbytes for h in self.host if h.pinned)

    def replan(self, available: int | None) -> None:
        """Re-size residency for `available` bytes (None: every block resident). What fits stays as it is until there is room for
        `grow_by` blocks more. What a patch wrote into blocks that stop being resident: `_demote`."""
        with self._lock:
            now, held = self._resident(), len(self.dev_slots)
            if available is None:
                resident, slots = list(range(len(self.blocks))), 0
            else:
                resident, slots = plan([b.size for b in self.blocks], self.scratch, self.rest_size, int(available), self.depth, now)
                more = max(len(resident) - len(now), len(resident) + slots - len(now) - held)
                fits = self._planned_bytes(now, held) + (self.scratch if held else 0) <= available
                if self._planned is not None and fits and more < self.grow_by:
                    resident, slots = sorted(now), held
            self.available = available
            self._set_plan(resident, slots)

    def shrink(self, missing: int) -> bool:
        """Give `missing` bytes of the accelerator back, in whole blocks; False (and nothing happens) when the smallest plan holds too much
        for that. Between two uses, so nothing is planned for what a running layer needs."""
        with self._lock:
            now = self._resident()
            target = self._planned_bytes(now, len(self.dev_slots)) - missing
            resident, slots = plan([b.size for b in self.blocks], 0, self.rest_size, target, self.depth, now)
            if self._planned_bytes(resident, slots) > target:
                return False
            self.available = target
            self._set_plan(resident, slots)
            return True

    def _set_plan(self, resident: list[int], slots: int) -> None:
        with self._lock:
            if self._planned == (frozenset(resident), slots):
                return
            self._drain()
            self._planned = None  # until all of it is done
            want = set(resident)
            for b in self.blocks:
                if b.resident and b.index not in want:
                    self._demote(b)
            self._slots(slots)
            promote = [b for b in self.blocks if not b.resident and b.index in want]
            items = []
            for b in promote:
                b.dev = self._t.empty(max(1, b.nbytes), dtype=self._t.uint8, device=self.device)
                items += [(src, b.dev[off : off + src.nbytes]) for _k, src, off in self._unique(b)]
            got, copied = staged_copy(self._t, self.files, items)
            self.stats["file_bytes"] += got
            self.stats["copied_bytes"] += copied
            for b in promote:
                b.digests = self._digests(b)
            for b in promote:  # only now: out of memory above leaves the blocks on their CPU tensors
                self._bind(b, b.dev)
                b.resident = True
            self._order = [b.index for b in self.blocks if not b.resident]
            self._pos = {i: k for k, i in enumerate(self._order)}
            self._planned = (frozenset(resident), slots)
            log.info("streaming %s", self.describe())

    def _digests(self, b: _Block) -> Any:
        return [_digest(self._t, b.dev[off : off + src.nbytes]) for _k, src, off in self._unique(b)]

    def _demote(self, b: _Block) -> None:
        """A resident block goes back to streaming. Tensors a patch with a record wrote (`TAKE_BACK`) go back to what they came from;
        others that changed on the device are copied to the CPU first."""
        before = {}
        for (r, _t), src in zip(b.refs, b.sources):
            t = self._take_back(r.owner, r.name)
            if t is not None:
                before[id(src)] = t
        others = []
        for (k, src, off), digest in zip(self._unique(b), b.digests):
            if id(src) in before:
                self._source(b, src, before[id(src)])
            else:
                others.append((k, src, off, digest))
        same = _same(self._t, others, lambda: ([_digest(self._t, b.dev[off : off + src.nbytes]) for _k, src, off, _d in others], [o[3] for o in others]))
        for (k, src, off, _d), same in zip(others, same):
            if not same or self.files.rewritten(src.tensor):
                self._source(b, src, _view(self._t, b.dev, off, b.refs[k][1]).to("cpu"))
        self._unbind(b)
        b.dev, b.digests, b.resident = None, None, False

    def _take_back(self, owner: Any, name: str) -> Any:
        fn = self.module.__dict__.get(TAKE_BACK)
        return None if fn is None else fn(owner, name)

    def _source(self, b: _Block, src: _Source, cpu: Any) -> None:
        """What came from `src` comes from the tensor `cpu` from now on."""
        if src.tensor.data_ptr() == cpu.data_ptr():
            return
        new = _Source(cpu, self.files)
        b.refs = [(r, cpu if s is src else t) for (r, t), s in zip(b.refs, b.sources)]
        b.sources = [new if s is src else s for s in b.sources]

    def rebase(self, owner: Any, name: str, cpu: Any) -> None:
        """The tensor `name` of `owner` comes from `cpu` from now on. Its copy on the device, if it has one, holds these values already."""
        with self._lock:
            for h in self._rest:
                if h.ref.name == name and h.ref.owner is owner:
                    if h.dev.data_ptr() == h.cpu.data_ptr():  # a CPU that stands in for the card: one tensor for both
                        h.bind(cpu)
                        h.dev = cpu
                    h.cpu, h.digest = cpu, _digest(self._t, h.dev)
                    return
            for b in self.blocks:
                for (r, _t), src in zip(b.refs, b.sources):
                    if r.name != name or r.owner is not owner:
                        continue
                    self._source(b, src, cpu)
                    if b.resident:
                        b.digests = self._digests(b)
                        return
                    if b.index in self._ready:  # copied in ahead of its turn, from what it came from before
                        s, fut = self._ready.pop(b.index)
                        fut.result()
                        self._dev_owner[s] = None
                    self._unbind(b)
                    return

    def pack(self, tensors: list[Any]) -> Packed:
        """The tensors a patch brings with a block each time it arrives, in page-locked memory until `unpack` or `remove`."""
        self._packs.append(Packed(self._t, tensors, cuda=self.cuda))
        return self._packs[-1]

    def unpack(self, packed: Packed) -> None:
        packed.close()
        self._packs = [p for p in self._packs if p is not packed]

    def _slots(self, n: int) -> None:
        if n == len(self.dev_slots) and (n == 0 or self.host):
            return
        self._free_slots()
        self.dev_slots = [self._t.empty(max(1, self.slot_bytes), dtype=self._t.uint8, device=self.device) for _ in range(n)]
        self._dev_owner = [None] * n
        self._dev_free = [None] * n
        self._dev_next = 0
        if n:
            ring = self._ring_n or (2 if n <= 2 else 3)
            self.host = [HostBuffer(self._t, self.slot_bytes, pin=self.cuda) for _ in range(ring)]
            self._host_events = [None] * ring
            self._host_next = 0

    def _free_slots(self) -> None:
        if self._stream is not None:
            self._stream.synchronize()  # nothing may still copy into a slot that is about to go
        for idx in list(self._bound):
            self._unbind(self.blocks[idx])
        self._ready.clear()
        for h in self.host:
            h.close()
        self.host, self._host_events, self.dev_slots, self._dev_owner, self._dev_free = [], [], [], [], []

    # -- copies --

    def _upload(self, b: _Block, dst: Any) -> Any:
        """Fill the next host slot with block `b` and copy it into device slot `dst`; the copy-done event (CUDA) or None."""
        t = self._t
        i = self._host_next
        self._host_next = (i + 1) % len(self.host)
        if self._host_events[i] is not None:
            self._host_events[i].synchronize()  # the slot's last H2D copy must be done before it is refilled
            self._host_events[i] = None
        host = self.host[i].t
        jobs = [(src, host[off : off + src.nbytes], 0, src.nbytes) for _k, src, off in self._unique(b)]
        got = _fill_many(t, self.files, jobs, pool=True)
        self.stats["file_bytes"] += got
        self.stats["copied_bytes"] += sum(s.nbytes for s, *_x in jobs) - got
        self.stats["ring_max_fill"] = max(self.stats["ring_max_fill"], b.nbytes)
        if not self.cuda:
            dst[: b.nbytes].copy_(host[: b.nbytes])
            return None
        with t.cuda.stream(self._stream):
            dst[: b.nbytes].copy_(host[: b.nbytes], non_blocking=True)
            ev = t.cuda.Event()
            ev.record(self._stream)
        self._host_events[i] = ev
        return ev

    def _bind(self, b: _Block, buf: Any) -> None:
        for (r, t), off in zip(b.refs, b.offsets):
            r.bind(_view(self._t, buf, off, t))

    def _unbind(self, b: _Block) -> None:
        for r, t in b.refs:
            r.bind(t)
        self._bound.pop(b.index, None)

    def _request(self, idx: int, avoid: int | None = None) -> None:
        """Start copying streamed block `idx` into the next device slot (never `avoid`, the slot bound now)."""
        if idx in self._ready or not self.dev_slots:
            return
        n = len(self.dev_slots)
        s = self._dev_next
        if n > 1 and s == avoid:
            s = (s + 1) % n
        self._dev_next = (s + 1) % n
        old = self._dev_owner[s]
        if old is not None:
            self._ready.pop(old, None)
            if self._bound.get(old) == s:  # left bound by a forward that raised: give it its CPU tensors back
                self._unbind(self.blocks[old])
        self._dev_owner[s] = idx
        free_ev, self._dev_free[s] = self._dev_free[s], None
        b, dst = self.blocks[idx], self.dev_slots[s]
        self.stats["uploads"] += 1

        def job() -> Any:
            with self._t.inference_mode():
                if free_ev is not None:
                    self._stream.wait_event(free_ev)  # the compute stream is done with the slot's last block
                return self._upload(b, dst)

        if self._worker is not None:
            fut = self._worker.submit(job)
        else:
            fut = Future()
            fut.set_result(job())
        self._ready[idx] = (s, fut)

    def _drain(self) -> None:
        for _s, fut in list(self._ready.values()):
            fut.result()
        if self._stream is not None:
            self._stream.synchronize()

    # -- hooks --

    def _enter(self, b: _Block) -> None:
        if b.resident:
            return
        with self._lock:
            if b.index in self._ready:
                self.stats["prefetched"] += 1
            else:
                self.stats["waited"] += 1
                self._request(b.index)
            s, fut = self._ready[b.index]
            ev = fut.result()
            if ev is not None:
                self._t.cuda.current_stream(self.device).wait_event(ev)
            self._bind(b, self.dev_slots[s])
            self._bound[b.index] = s
            k = self._pos[b.index]
            for step in range(1, min(len(self.dev_slots), len(self._order))):
                self._request(self._order[(k + step) % len(self._order)], avoid=s)
        for fn in self.on_upload:
            fn(b.index, b.module)

    def _leave(self, b: _Block) -> None:
        if b.resident:
            return
        with self._lock:
            s = self._bound.get(b.index)
            self._unbind(b)
            if s is None:
                return
            self._ready.pop(b.index, None)
            if self._dev_owner[s] == b.index:
                self._dev_owner[s] = None
            if self.cuda:
                ev = self._t.cuda.Event()
                ev.record(self._t.cuda.current_stream(self.device))
                self._dev_free[s] = ev

    # -- handle --

    def remove(self) -> bool:
        """Take the hooks off and put every tensor back on the CPU; what was written on the device is kept (copied) unless a patch has a
        record of it. What was added to the module while it streamed (a vision tower) leaves the device too."""
        with self._lock:
            self._drain()
            for b in self.blocks:
                for h in b.handles:
                    h.remove()
                b.handles.clear()
                if b.resident:
                    self._demote(b)
            self._free_slots()
            release(self._t, self._rest, self.files, self._take_back)
            self._rest = []
            while self._packs:
                self._packs.pop().close()
            mark_streamed(self.module, None)
            to_host(self._t, self.module, files=self.files)
            if self._worker is not None:
                self._worker.shutdown(wait=True)
            self.files.close()
        return True

    def describe(self) -> str:
        res = [b for b in self.blocks if b.resident]
        mb = lambda n: f"{n / 1e6:.0f} MB"  # noqa: E731
        ring = f"{len(self.host)} x {mb(self.slot_bytes)} {'pinned' if self.pinned_bytes() else 'pageable'} ring" if self.host else "no ring"
        return (f"{len(self.blocks)} blocks, {len(res)} resident ({mb(sum(b.size for b in res))}), "
                f"{len(self.blocks) - len(res)} streamed through {len(self.dev_slots)} device slots of {mb(self.slot_bytes)} and a {ring}; "
                f"rest {mb(self.rest_size)}, scratch {mb(self.scratch)}, plan for {mb(self.available) if self.available is not None else 'everything'}; "
                f"{self.stats['uploads']} uploads ({self.stats['waited']} waited), {mb(self.stats['file_bytes'])} read from files")


def install(torch: Any, module: Any, onload: Any, offload: Any = "cpu", available: int | None = None, **kw: Any) -> BlockStreamer:
    """The manager's group-offload hook: a `BlockStreamer` for `module` that may hold `available` accelerator bytes
    (`offload` is where the module lives, always the CPU)."""
    if not hasattr(module, "register_forward_pre_hook"):
        raise TypeError(f"{type(module).__name__} is not a torch module; sequential offload needs one")
    return BlockStreamer(torch, module, onload, available, **kw)
