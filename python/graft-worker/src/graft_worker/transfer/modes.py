"""Which transfer modes this worker offers in `hello`. Shared memory is probed once with a throw-away segment."""

from __future__ import annotations

import os
from functools import cache

ALL = ("inline", "shm", "chunked", "file")


@cache
def shm_works() -> bool:
    """A 4 KiB segment can be created, written and removed."""
    try:
        from multiprocessing import shared_memory

        seg = shared_memory.SharedMemory(name=f"grprobe-{os.getpid()}", create=True, size=4096, track=False)
        try:
            seg.buf[0] = 1
        finally:
            seg.close()
            seg.unlink()
        return True
    except Exception:  # noqa: BLE001 - any failure means "not available here"
        return False


def available_modes() -> list[str]:
    return [m for m in ALL if m != "shm" or shm_works()]
