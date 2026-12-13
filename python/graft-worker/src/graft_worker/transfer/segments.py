"""Worker-side shared-memory segments: creation with the space reserved up front (a full tmpfs would
otherwise kill the process with SIGBUS on first touch), a pool of recycled segments per size class, and
read access to segments the host created. `track=False` keeps Python's resource tracker from unlinking a
segment the other side still reads. Ownership: the creator keeps a segment until the reader answers
`transfer_done`; then it goes back to the pool (or is unlinked when the pool is full)."""

from __future__ import annotations

import os
import re
from multiprocessing import shared_memory
from typing import Any

import graft as g

from graft_worker.transfer.layout import size_class

MAX_FREE = 4
MAX_FREE_BYTES = 2 << 30
_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,200}$")


def check_name(name: str, prefix: str) -> None:
    """A segment name from the host is one of ours: right prefix, no path characters."""
    if not _NAME.match(name) or not name.startswith(prefix):
        raise g.UserError(f"shared-memory segment {name!r} is not one this worker may open")


def _release_views(shm: shared_memory.SharedMemory) -> None:
    """`close()` fails while a tensor still views the buffer; collect, then try once more."""
    try:
        shm.close()
    except BufferError:
        import gc

        gc.collect()
        shm.close()


class Segment:
    def __init__(self, name: str, shm: shared_memory.SharedMemory, size: int) -> None:
        self.name = name
        self.shm = shm
        self.size = size

    @property
    def buf(self) -> memoryview:
        return self.shm.buf

    def destroy(self) -> None:
        try:
            _release_views(self.shm)
        finally:
            try:
                self.shm.unlink()
            except FileNotFoundError:
                pass


class SegmentPool:
    """Segments this worker created, named `<prefix>-<seq>`."""

    def __init__(self, prefix: str) -> None:
        self._prefix = prefix
        self._seq = 0
        self._free: dict[int, list[Segment]] = {}
        self._busy: dict[str, Segment] = {}
        self.created = 0
        self.reused = 0

    def acquire(self, length: int) -> Segment:
        cls = size_class(length)
        free = self._free.get(cls)
        if free:
            seg = free.pop()
            self.reused += 1
        else:
            self._seq += 1
            seg = self._create(f"{self._prefix}-{self._seq}", cls)
            self.created += 1
        self._busy[seg.name] = seg
        return seg

    @staticmethod
    def _create(name: str, size: int) -> Segment:
        try:
            shm = shared_memory.SharedMemory(name=name, create=True, size=size, track=False)
        except OSError as e:
            raise g.Unsupported(f"cannot create a {size // 1_000_000} MB shared-memory segment: {e}") from None
        fd = getattr(shm, "_fd", -1)
        if fd >= 0 and hasattr(os, "posix_fallocate"):
            try:
                os.posix_fallocate(fd, 0, size)
            except OSError as e:
                shm.close()
                shm.unlink()
                raise g.Unsupported(f"not enough shared memory for {size // 1_000_000} MB: {e}") from None
        return Segment(name, shm, size)

    def release(self, name: str) -> bool:
        """The host is done reading `name`: recycle it. False when the name is not one we hold."""
        seg = self._busy.pop(name, None)
        if seg is None:
            return False
        free = self._free.setdefault(seg.size, [])
        held = sum(s.size for group in self._free.values() for s in group)
        if sum(len(grp) for grp in self._free.values()) >= MAX_FREE or held + seg.size > MAX_FREE_BYTES:
            seg.destroy()
        else:
            free.append(seg)
        return True

    def close(self) -> None:
        for seg in [*self._busy.values(), *(s for grp in self._free.values() for s in grp)]:
            seg.destroy()
        self._busy.clear()
        self._free.clear()

    def stats(self) -> str:
        free = sum(len(grp) for grp in self._free.values())
        return f"{self.created} created, {self.reused} reused, {len(self._busy)} in flight, {free} pooled"


def open_host_segment(name: str, prefix: str, length: int) -> shared_memory.SharedMemory:
    """Attach to a segment the host created for an import."""
    check_name(name, prefix)
    try:
        shm = shared_memory.SharedMemory(name=name, track=False)
    except (FileNotFoundError, OSError) as e:
        raise g.UserError(f"shared-memory segment {name} cannot be opened: {e}") from None
    if shm.size < length:
        _release_views(shm)
        raise g.UserError(f"segment {name} holds {shm.size} bytes, the bundle needs {length}")
    return shm


def close_view(shm: Any) -> None:
    _release_views(shm)
