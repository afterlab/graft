"""The two cache tiers: a RAM LRU by bytes and safetensors files on disk (LRU by access time)."""

from __future__ import annotations

import json
import os
import sys
import threading
from collections import OrderedDict
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

import torch

RAM_BYTES = 2 << 30
DISK_BYTES = 5 << 30
ENTRY_DISK_CAP = 1 << 30  # one entry above this is not written to disk (very large stacks)
RAM_RESERVE = 2 << 30  # host RAM kept free before tier 1 gives any back
RAM_COMFORT = 6 << 30  # at or above this available RAM tier 1 may use its whole budget


def cache_dir() -> Path:
    env = os.environ.get("GRAFT_TE_CACHE_DIR")
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "graft" / "cache" / "te"


def available_ram() -> int | None:
    """Available host RAM as the worker reports it (graft_worker.system), None when that is not importable."""
    try:
        from graft_worker.system import ram_info

        return int(ram_info().free)
    except Exception:
        return None


def ram_budget(limit: int = RAM_BYTES, free: int | None = None) -> int:
    """Tier-1 budget: `limit` while available RAM is comfortable, shrinking to 0 as it falls to the reserve."""
    free = available_ram() if free is None else free
    if free is None or free >= RAM_COMFORT:
        return limit
    return max(0, min(limit, (free - RAM_RESERVE) // 2))


# --- tensors <-> safetensors ------------------------------------------------------------------------------------


def _nbytes(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, (list, tuple)):
        return sum(_nbytes(o) for o in obj)
    if isinstance(obj, dict):
        return sum(_nbytes(o) for o in obj.values())
    if is_dataclass(obj) and not isinstance(obj, type):
        return sum(_nbytes(getattr(obj, f.name)) for f in fields(obj))
    return 64


def _pack(obj: Any, tensors: dict[str, torch.Tensor]) -> Any:
    if isinstance(obj, torch.Tensor):
        name = f"t{len(tensors)}"
        tensors[name] = obj.detach().cpu().contiguous().clone()
        return {"$t": name}
    if isinstance(obj, tuple):
        return {"$tuple": [_pack(o, tensors) for o in obj]}
    if isinstance(obj, list):
        return [_pack(o, tensors) for o in obj]
    if isinstance(obj, dict):
        if not all(isinstance(k, str) for k in obj):
            raise TypeError("non-string dict key")
        return {"$dict": {k: _pack(v, tensors) for k, v in obj.items()}}
    if is_dataclass(obj) and not isinstance(obj, type):
        return {"$dc": f"{type(obj).__module__}:{type(obj).__qualname__}", "f": {f.name: _pack(getattr(obj, f.name), tensors) for f in fields(obj)}}
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    raise TypeError(f"cannot cache a {type(obj).__name__}")


def _unpack(node: Any, tensors: dict[str, torch.Tensor]) -> Any:
    if isinstance(node, list):
        return [_unpack(n, tensors) for n in node]
    if isinstance(node, dict):
        if "$t" in node:
            return tensors[node["$t"]]
        if "$tuple" in node:
            return tuple(_unpack(n, tensors) for n in node["$tuple"])
        if "$dict" in node:
            return {k: _unpack(v, tensors) for k, v in node["$dict"].items()}
        if "$dc" in node:
            import importlib

            module, qual = node["$dc"].split(":")
            cls = importlib.import_module(module)
            for part in qual.split("."):
                cls = getattr(cls, part)
            return cls(**{k: _unpack(v, tensors) for k, v in node["f"].items()})
    return node


def save(path: Path, value: Any) -> None:
    from safetensors.torch import save_file

    tensors: dict[str, torch.Tensor] = {}
    tree = _pack(value, tensors)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    save_file(tensors, str(tmp), metadata={"graft_te": json.dumps(tree, separators=(",", ":"))})
    os.replace(tmp, path)


def load(path: Path) -> Any:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        tree = json.loads((f.metadata() or {})["graft_te"])
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    return _unpack(tree, tensors)


# --- the cache --------------------------------------------------------------------------------------------------


class Cache:
    """Tier 1 (RAM, `ram_bytes`) over tier 2 (`directory`, `disk_bytes`, None: no disk tier)."""

    def __init__(self, directory: Path | None, ram_bytes: int = RAM_BYTES, disk_bytes: int = DISK_BYTES, *, free_ram=available_ram) -> None:
        self.directory = directory
        self.ram_bytes = ram_bytes
        self.disk_bytes = disk_bytes
        self._free_ram = free_ram
        self._ram: OrderedDict[str, tuple[Any, int]] = OrderedDict()
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._ram.clear()

    def _shrink(self) -> None:
        budget = ram_budget(self.ram_bytes, self._free_ram())
        used = sum(n for _v, n in self._ram.values())
        while self._ram and used > budget:
            _k, (_v, n) = self._ram.popitem(last=False)
            used -= n

    def _file(self, key: str) -> Path | None:
        return None if self.directory is None else self.directory / f"{key}.safetensors"

    def get(self, key: str) -> Any | None:
        with self._lock:
            hit = self._ram.get(key)
            if hit is not None:
                self._ram.move_to_end(key)
                return hit[0]
        path = self._file(key)
        if path is None or not path.is_file():
            return None
        try:
            value = load(path)
            os.utime(path)  # the access time orders the disk LRU even on noatime mounts
        except Exception:
            path.unlink(missing_ok=True)  # a truncated or foreign file: drop it, encode again
            return None
        self._remember(key, value)
        return value

    def put(self, key: str, value: Any) -> None:
        try:
            self._remember(key, value)
            path = self._file(key)
            if path is not None and _nbytes(value) <= ENTRY_DISK_CAP and not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                save(path, value)
                self._prune()
        except Exception:
            pass  # the cache is an optimisation: a full disk or an uncacheable value never fails an encode

    def _remember(self, key: str, value: Any) -> None:
        n = _nbytes(value)
        with self._lock:
            if n <= ram_budget(self.ram_bytes, self._free_ram()):
                self._ram[key] = (value, n)
                self._ram.move_to_end(key)
            self._shrink()

    def _prune(self) -> None:
        files = [(p, p.stat()) for p in self.directory.glob("*.safetensors")]
        total = sum(st.st_size for _p, st in files)
        for p, st in sorted(files, key=lambda x: max(x[1].st_atime, x[1].st_mtime)):
            if total <= self.disk_bytes:
                break
            p.unlink(missing_ok=True)
            total -= st.st_size


_default: Cache | None = None


def default_cache() -> Cache:
    global _default
    if _default is None:
        _default = Cache(cache_dir())
    return _default
