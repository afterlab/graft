"""What the worker knows about the machine: runtime and device descriptions for `hello`, memory
numbers for `model_state`. torch is optional (an environment may not have it)."""

from __future__ import annotations

import platform
import sys
from importlib import metadata

import graft

from graft_worker import _protocol as p

def torch_module():
    """The torch module when this environment has it (imported once, here), else None."""
    try:
        import torch

        return torch
    except ImportError:
        return None


def ram_info() -> p.MemInfo:
    ram = graft.ram_info()
    return p.MemInfo(total=ram.total, free=ram.free, reserved=None)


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
        return graft.__version__
