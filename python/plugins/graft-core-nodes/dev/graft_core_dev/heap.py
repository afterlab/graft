"""The C heap of a process that runs tiny networks on full-size frames (the streamed-models check). glibc raises its mmap
threshold up to 32 MB as large blocks are freed; from then on blocks of a few MB come from the heap, and the many maps of 1 to
30 MB that 4 to 16 channels of a 512 x 512 tile make fragment it until it is never given back: Kandinsky VSR's decode held
15 GB on a CI runner of 16 GB (glibc 2.35), against 2 GB with a fixed threshold, and the runner stopped. A fixed threshold
puts every block of THRESHOLD bytes and more in a mapping of its own, returned to the system when it is freed."""

from __future__ import annotations

import ctypes
import sys

M_MMAP_THRESHOLD = -3  # mallopt's parameter (malloc.h); setting it turns glibc's moving threshold off
THRESHOLD = 1 << 20


class _MallInfo2(ctypes.Structure):
    _fields_ = [(n, ctypes.c_size_t) for n in ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")]


def _libc():
    if not sys.platform.startswith("linux"):
        return None
    try:
        return ctypes.CDLL(None)
    except OSError:
        return None


def steady() -> bool:
    """Blocks of THRESHOLD bytes and more each in a mapping of their own, for the rest of the process. False where the C library
    has no such setting (not glibc)."""
    libc = _libc()
    if libc is None or not hasattr(libc, "mallopt"):
        return False
    libc.mallopt.argtypes, libc.mallopt.restype = [ctypes.c_int, ctypes.c_int], ctypes.c_int
    return libc.mallopt(M_MMAP_THRESHOLD, THRESHOLD) == 1


def mapped() -> int | None:
    """Bytes of the blocks malloc holds in mappings of their own (glibc 2.33 and later; None elsewhere)."""
    libc = _libc()
    if libc is None or not hasattr(libc, "mallinfo2"):
        return None
    libc.mallinfo2.restype = _MallInfo2
    return int(libc.mallinfo2().hblkhd)
