"""What running out of memory teaches about a call: how much it needs beside its models, and how much of them it may keep.

A call that failed is planned again from what is known then: the bytes its models held, the bytes the call itself had taken (`need` starts with
them) and the piece it asked for and did not get. The next try keeps `NEED_MARGIN` times that free (what the call would have asked for after it
is not known) and at most half of what each model held; the last try streams every block. `ModelManager` keeps this per node, its sizes and
the models of the call (`call_size`) until the worker ends, so the same call does not fail first the next time. It is used only while the
whole models and the need do not fit together: a card with more free memory runs the call as if nothing had happened."""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from typing import Any

NEED_MARGIN = 1.25
_UNITS = {"bytes": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}
_AMOUNT = r"([\d.]+) (bytes|KiB|MiB|GiB)"
_ASKED = re.compile("Tried to allocate " + _AMOUNT)
_ALLOCATED = re.compile(_AMOUNT + " is allocated by PyTorch")
_FREE = re.compile("of which " + _AMOUNT + " is free")


def _bytes(pattern: re.Pattern[str], text: str) -> int:
    m = pattern.search(text)
    return int(float(m.group(1)) * _UNITS[m.group(2)]) if m else 0


def of_the_card(exc: BaseException) -> bool:
    """Whether an out-of-memory error is the accelerator's: a plain MemoryError and PyTorch's CPU allocator are the host's."""
    return not (type(exc) is MemoryError or "can't allocate memory" in str(exc))


def asked_for(exc: BaseException) -> int:
    """The bytes the failed allocation wanted, from PyTorch's message (0 when another library ran out)."""
    return _bytes(_ASKED, str(exc))


def allocated(exc: BaseException) -> int:
    """The bytes PyTorch had given out when it ran out, from its message: what an unwound expression held is gone by the time it is caught."""
    return _bytes(_ALLOCATED, str(exc))


def free(exc: BaseException) -> int:
    """The bytes of the card that were free then, from PyTorch's message."""
    return _bytes(_FREE, str(exc))


@dataclass
class Lesson:
    need: int = 0  # bytes the call took beside its models when it failed, with the piece it did not get
    keep: dict[str, int] = field(default_factory=dict)  # model key -> the most it may hold

    @property
    def workspace(self) -> int:
        return int(self.need * NEED_MARGIN)


def call_size(node: str, ports: list[dict[str, Any]], values: dict[str, Any]) -> tuple[Any, ...]:
    """What tells one call of a node from a larger or smaller one: its numbers but the seeds, and the shapes of its latents and pictures. Tensors of
    up to three dimensions outside a latent are texts, whose length does not count: another prompt is the same size."""
    seeds = {p["name"] for p in ports if p.get("ty") == "Seed"}
    found: list[Any] = [node]

    def walk(v: Any, latent: bool) -> None:
        if isinstance(v, (bool, int, float)):
            found.append(v)
        elif hasattr(v, "shape") and hasattr(v, "dtype"):
            if latent or len(v.shape) > 3:
                found.append(tuple(int(n) for n in v.shape))
        elif getattr(v, "lazy", False) and not getattr(v, "loaded", True):  # a video still in its file: reading its frames or sound decodes them
            found.append((int(v.frame_count), int(v.height), int(v.width), 3))
        elif isinstance(v, dict):
            for k in sorted(v, key=str):
                walk(v[k], latent)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x, latent)
        elif dataclasses.is_dataclass(v) and not hasattr(v, "descriptor"):  # a model is told apart by its key
            for f in dataclasses.fields(v):
                walk(getattr(v, f.name), latent or hasattr(v, "samples"))

    for name in sorted(values):
        if name not in seeds:
            found.append(name)
            walk(values[name], False)
    return tuple(found)
