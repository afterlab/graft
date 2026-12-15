"""What the worker knows about the machine: runtime and device descriptions for `hello`, memory
numbers for `model_state`. torch is optional (an environment may not have it)."""

from __future__ import annotations

import os
import platform
import sys
from importlib import metadata

from graft_worker import _protocol as p

def torch_module():
    """The torch module when this environment has it (imported once, here), else None."""
    try:
        import torch

        return torch
    except ImportError:
        return None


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


def ram_info() -> p.MemInfo:
    if sys.platform == "win32":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "free", "ptotal", "pfree", "vtotal", "vfree", "xfree")
            ]

        s = Status()
        s.length = ctypes.sizeof(Status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))  # type: ignore[attr-defined]
        return p.MemInfo(total=s.total, free=s.free, reserved=None)
    total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    if sys.platform == "darwin":
        return p.MemInfo(total=total, free=_macos_available() or total, reserved=None)
    free = total
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    free = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    return p.MemInfo(total=total, free=free, reserved=None)


def devices(torch) -> list[p.DeviceInfo]:
    found: list[p.DeviceInfo] = []
    if torch is not None and torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            kind = "rocm" if getattr(torch.version, "hip", None) else "cuda"
            found.append(p.DeviceInfo(index=i, kind=kind, name=props.name, total_bytes=props.total_memory,
                                      capability=f"{props.major}.{props.minor}"))
    found.append(p.DeviceInfo(index=len(found), kind="cpu", name=platform.processor() or "cpu",
                              total_bytes=ram_info().total, capability=None))
    return found


def runtime(torch) -> p.RuntimeInfo:
    return p.RuntimeInfo(
        python=platform.python_version(),
        torch=getattr(torch, "__version__", None),
        cuda=getattr(getattr(torch, "version", None), "cuda", None) if torch is not None else None,
        platform=sys.platform,
    )


def sdk_version() -> str:
    try:
        return metadata.version("graft-sdk")
    except metadata.PackageNotFoundError:
        import graft

        return graft.__version__
