"""What the machine has: its RAM."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class RamInfo:
    """Bytes of RAM: all of it, and what a program can still take without swapping."""

    total: int
    free: int


def _macos_available() -> int | None:
    """Free and inactive pages: what macOS can hand out without compressing or swapping."""
    import ctypes

    class Statistics(ctypes.Structure):  # vm_statistics64: the counts read here come first
        _fields_ = [(n, ctypes.c_uint32) for n in ("free", "active", "inactive", "wire")] + [("rest", ctypes.c_uint64 * 32)]

    try:
        libc = ctypes.CDLL(None)
        libc.mach_host_self.restype = ctypes.c_uint32
        stats, count = Statistics(), ctypes.c_uint32(38)  # HOST_VM_INFO64_COUNT
        host = ctypes.c_uint32(libc.mach_host_self())
        if libc.host_statistics64(host, 4, ctypes.byref(stats), ctypes.byref(count)) != 0:  # HOST_VM_INFO64
            return None
    except (OSError, AttributeError):
        return None
    return (stats.free + stats.inactive) * os.sysconf("SC_PAGE_SIZE")


def ram_info() -> RamInfo:
    """The RAM of this machine now."""
    if sys.platform == "win32":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "free", "ptotal", "pfree", "vtotal", "vfree", "xfree")
            ]

        s = Status()
        s.length = ctypes.sizeof(Status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))  # type: ignore[attr-defined]
        return RamInfo(total=s.total, free=s.free)
    total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    if sys.platform == "darwin":
        return RamInfo(total=total, free=_macos_available() or total)
    free = total
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    free = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    return RamInfo(total=total, free=free)
