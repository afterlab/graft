"""LoRA side inputs: what a LoRA file asks the network to take besides its weights (the LTX IC-LoRA hook).

An in-context LoRA (LTX IC-LoRA) is trained with extra conditioning tokens, for example a downscaled reference video,
and its file says so in its metadata. A family registers a reader for its arch root; `LoadLoRA` calls it with the
file's metadata and key names, and a non-empty result is appended to the patched model's descriptor under
`lora_inputs` (`{"sha256": ..., "name": ..., "strength": ..., **result}`). The family's adapter reads them with
`side_inputs(descriptor)` when it builds the network call. Files without such metadata change nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from graft_core import owners

KEY = "lora_inputs"
_READERS: dict[str, Callable[[Mapping[str, Any], Iterable[str]], dict[str, Any] | None]] = {}


def register_lora_inputs(arch_root: str, reader: Callable[[Mapping[str, Any], Iterable[str]], dict[str, Any] | None]) -> None:
    """`reader(metadata, keys)` for LoRA files loaded onto models of `arch_root` (`ltx2`, ...): the file's metadata and key names to
    what the family's adapter needs (found again with `side_inputs(descriptor)`), or None for an ordinary LoRA."""
    owners.claim("LoRA reader", str(arch_root), same=_READERS.get(str(arch_root)) is reader)
    _READERS[str(arch_root)] = reader


def read(arch: str, metadata: Mapping[str, Any], keys: Iterable[str]) -> dict[str, Any] | None:
    reader = _READERS.get(arch.split(".")[0])
    return None if reader is None else (reader(metadata, keys) or None)


def with_inputs(descriptor: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
    """A copy of `descriptor` with one more side-input entry."""
    return {**descriptor, KEY: [*(descriptor.get(KEY) or []), dict(entry)]}


def side_inputs(descriptor: Mapping[str, Any]) -> list[dict[str, Any]]:
    """What the LoRA files on a model ask for beside their weights, one entry per file (`name`, `strength` and what the reader gave)."""
    return list(descriptor.get(KEY) or [])
