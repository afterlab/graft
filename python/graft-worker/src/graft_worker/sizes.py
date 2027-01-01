"""What a value really holds in memory: every tensor storage and buffer it reaches, keyed by where the bytes are, so a
tensor two values share is found to be the same one. Models are not followed: the model manager counts those."""

from __future__ import annotations

import functools
import os
import sys
import types
import weakref
from pathlib import PurePath
from typing import Any

import graft as g

Block = tuple[int, bool]  # bytes, on the accelerator

MAX_OBJECTS = 20_000  # objects looked at per value: the tensors of any value sit near its top
LONG_LIST = 10_000  # a longer list holds numbers or text: its own table is counted, not its items
SMALL = 4096  # text and byte strings under this are not worth an entry

_LEAVES = (bool, int, float, complex, type(None), type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType, types.MethodType,
           types.GeneratorType, functools.partial, weakref.ReferenceType, g.ModelHandle, g.ModelFileRef, g.ModelDirRef)


def _attributes(v: Any) -> list[Any]:
    """The values in an object's own storage. Properties are not read: one could decode a whole file."""
    out = list(getattr(v, "__dict__", {}).values())
    for cls in type(v).__mro__:
        for slot in cls.__dict__.values():
            if isinstance(slot, types.MemberDescriptorType):
                try:
                    out.append(slot.__get__(v, type(v)))
                except AttributeError:  # never set
                    pass
    return out


def _tensor(torch: Any, t: Any, found: dict[Any, Block], more: list[Any]) -> None:
    vram = t.device.type not in ("cpu", "meta")
    if t.device.type == "meta":
        return
    if hasattr(type(t), "__tensor_flatten__"):  # a wrapper (quantised weights): its inner tensors hold the bytes
        more.extend(getattr(t, n) for n in t.__tensor_flatten__()[0])
        return
    try:
        s = t.untyped_storage()
        n, at = int(s.nbytes()), int(s.data_ptr())
    except (RuntimeError, NotImplementedError):  # sparse layouts have no storage of their own
        if t.layout == torch.sparse_coo:
            more.extend((t._indices(), t._values()))
        else:
            found[("object", id(t))] = (t.numel() * t.element_size(), vram)
        return
    if n:
        found[(str(t.device), at)] = (n, vram)


def _array(np: Any, a: Any, found: dict[Any, Block], more: list[Any]) -> None:
    while isinstance(a.base, np.ndarray):
        a = a.base
    if a.base is not None and type(a.base).__module__.startswith("torch"):
        more.append(a.base)  # a view of a tensor
    elif a.nbytes:
        found[("cpu", int(a.__array_interface__["data"][0]))] = (int(a.nbytes), False)


def blocks(value: Any, temp: str = "", files: set[str] | None = None) -> dict[Any, Block]:
    """Every block of memory `value` holds, by a key that is the same for every value holding it. `files` gets the paths
    under the folder `temp` it refers to."""
    inside = os.path.join(temp, "") if temp and files is not None else None
    torch, np = sys.modules.get("torch"), sys.modules.get("numpy")
    found: dict[Any, Block] = {}
    seen: set[int] = set()
    todo = [value]
    while todo and len(seen) < MAX_OBJECTS:
        v = todo.pop()
        if isinstance(v, _LEAVES) or id(v) in seen:
            continue
        seen.add(id(v))
        path = v.path if isinstance(v, g.FileValue) else v
        if inside and isinstance(path, (str, PurePath)) and str(path).startswith(inside):
            files.add(str(path))
        if isinstance(v, (PurePath, g.FileValue)):
            continue
        if torch is not None and isinstance(v, torch.Tensor):
            _tensor(torch, v, found, todo)
        elif torch is not None and isinstance(v, torch.nn.Module):
            continue
        elif np is not None and isinstance(v, np.ndarray):
            _array(np, v, found, todo)
        elif isinstance(v, (str, bytes, bytearray, memoryview)):
            n = v.nbytes if isinstance(v, memoryview) else len(v)
            if n >= SMALL:
                found[("object", id(v))] = (n, False)
        elif isinstance(v, dict):
            todo.extend(v.values())
        elif isinstance(v, (list, tuple, set, frozenset)):
            if len(v) > LONG_LIST:
                found[("object", id(v))] = (sys.getsizeof(v), False)
            else:
                todo.extend(v)
        elif hasattr(v, "getbands") and hasattr(v, "size"):  # a decoded PIL image keeps its pixels in C
            w, h = v.size
            found[("object", id(v))] = (w * h * len(v.getbands()), False)
        elif not type(v).__module__.startswith("graft_worker."):
            todo.extend(_attributes(v))
    return found
