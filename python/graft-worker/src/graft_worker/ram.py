"""The worker's own memory, given back to the system. Freed tensors of a few MB stay in the C allocator's
heap (glibc raises its mmap threshold to 32 MB as large blocks are freed), so a worker that dropped gigabytes
of results still looked as large as before to the rest of the machine."""

from __future__ import annotations

import ctypes
import sys
import threading

IDLE_BYTES = 64 << 20  # a heap holding less free memory than this is left alone
GROWN_BYTES = 512 << 20  # after a task: growth since the last look that makes a trim worth its time

_lock = threading.Lock()
_private_seen = 0


class _MallInfo2(ctypes.Structure):
    _fields_ = [(n, ctypes.c_size_t) for n in ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")]


def _functions():
    """(trim, idle): hand free heap memory to the system, and the bytes the heap holds free (None when it cannot say)."""
    try:
        if sys.platform.startswith("linux"):
            libc = ctypes.CDLL(None)
            trim = libc.malloc_trim  # glibc only; musl returns freed blocks itself
            trim.argtypes, trim.restype = [ctypes.c_size_t], ctypes.c_int
            idle = None
            if hasattr(libc, "mallinfo2"):
                libc.mallinfo2.restype = _MallInfo2
                idle = lambda: int(libc.mallinfo2().fordblks)  # noqa: E731
            return (lambda: trim(0)), idle
        if sys.platform == "win32":
            return ctypes.CDLL("ucrtbase")._heapmin, None
        if sys.platform == "darwin":
            relief = ctypes.CDLL(None).malloc_zone_pressure_relief
            relief.argtypes, relief.restype = [ctypes.c_void_p, ctypes.c_size_t], ctypes.c_size_t
            return (lambda: relief(None, 0)), None
    except (OSError, AttributeError):
        pass
    return None, None


_trim, _idle = _functions()


def give_back() -> bool:
    """Hand the heap's free memory to the system. False when there is nothing worth it, or no way to."""
    if _trim is None or (_idle is not None and _idle() < IDLE_BYTES):
        return False
    with _lock:
        _trim()
    return True


def private_bytes() -> int | None:
    """The process's own pages in RAM, mapped files left out (Linux; None elsewhere)."""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("RssAnon:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


def after_task() -> bool:
    """Trim when the process grew a lot since the last look and its heap holds much of that free: what a LoRA merge or a
    model on its way to the accelerator leaves. Cheap when there is nothing to do."""
    global _private_seen
    now = private_bytes()
    if now is None or _idle is None:
        return False
    if now < _private_seen + GROWN_BYTES or _idle() < GROWN_BYTES:
        _private_seen = min(_private_seen, now) if _private_seen else now
        return False
    trimmed = give_back()
    _private_seen = private_bytes() or now
    return trimmed
