"""LoRA files: read once (safetensors only), keep a few parsed files, plan them per target index.

Pickle-based files (`.pt`, `.ckpt`, `.bin`) are refused: a LoRA never runs code. The cache keeps the most recently
used files by identity (content hash from the registry, else path + size + modification time) so that a strength
change or a re-run re-applies from memory without reading the file again.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import torch

from leaxer_core.loading.state_dict import WeightsFormatError, read_header
from leaxer_core.loras.mapping import MappingReport, Planned, plan_file
from leaxer_core.loras.targets import TargetIndex

MAX_FILES = 4


class LoraFileError(ValueError):
    """Not a LoRA file we read (wrong format, unreadable)."""


@dataclass
class LoraFile:
    identity: str
    path: Path
    tensors: dict[str, torch.Tensor]
    metadata: dict[str, object]
    plans: dict[tuple, tuple[list[Planned], MappingReport]] = field(default_factory=dict)

    def plan(self, index: TargetIndex, namespaces: Iterable[str], key: tuple) -> tuple[list[Planned], MappingReport]:
        cache_key = (key, tuple(sorted(namespaces)))
        if cache_key not in self.plans:
            self.plans[cache_key] = plan_file(self.tensors, self.metadata, index, cache_key[1])
        return self.plans[cache_key]


def check_format(path: Path) -> None:
    if path.suffix.lower() != ".safetensors":
        raise LoraFileError(f"{path.name}: LoRA files are read as safetensors only (pickle formats can run code)")


def header_tensors(path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    """Meta tensors of the right shapes (no data) and the metadata: enough to plan and report."""
    path = Path(path)
    check_format(path)
    try:
        table, meta = read_header(path)
    except (WeightsFormatError, OSError) as err:
        raise LoraFileError(f"{path.name}: {err}") from err
    return {k: torch.empty(v.shape, device="meta") for k, v in table.items()}, meta


_lock = threading.Lock()
_files: OrderedDict[str, LoraFile] = OrderedDict()


def read_lora(path: str | Path, identity: str) -> LoraFile:
    """The file's tensors on the CPU in their stored dtype (cached by identity)."""
    from safetensors import safe_open

    path = Path(path)
    check_format(path)
    with _lock:
        cached = _files.get(identity)
        if cached is not None:
            _files.move_to_end(identity)
            return cached
    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            tensors = {k: handle.get_tensor(k) for k in handle.keys()}
            meta = dict(handle.metadata() or {})
    except (OSError, ValueError) as err:
        raise LoraFileError(f"{path.name}: {err}") from err
    loaded = LoraFile(identity, path, tensors, meta)
    with _lock:
        _files[identity] = loaded
        while len(_files) > MAX_FILES:
            _files.popitem(last=False)
    return loaded
