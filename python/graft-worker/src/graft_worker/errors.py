"""Exception → protocol `ErrorInfo`. Exceptions map to error kinds: OutOfMemoryError → out_of_memory
(after emptying the cache), graft.Cancelled → cancelled, graft.UserError → invalid_input,
ImportError / graft.Dependency → dependency, graft.ModelLoadError → model_load, graft.Unsupported →
unsupported, anything else → internal. The first line of the text is the message (300 characters); the detail holds
the traceback, or for invalid_input the lines after the first."""

from __future__ import annotations

import gc
import sys
import traceback
from typing import Any

import graft as g
from graft.memory import is_out_of_memory

from graft_worker import _protocol as p
from graft_worker.guard import Stopped

MESSAGE_LIMIT = 300
DETAIL_LIMIT = 6000
HINTS: dict[str, str] = {
    "out_of_memory": "Lower the resolution or batch size, or choose a memory mode that offloads models.",
    "dependency": "The node's environment lacks a package; update or repair the environment.",
    "held": "Run without hold to let the node do this.",
    "model_load": "Check that the model file is complete and matches the loader.",
}

OTHERS_SHARE = 4  # other programs are named in an out-of-memory message when they hold at least this part (1/4) of the card


class ValueMissing(Exception):
    """An input refers to a resident value this worker no longer holds (it restarted or released it)."""


def free_memory_after_oom() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def card_use(device: Any = None) -> tuple[int, int] | None:
    """(bytes of the card this worker's PyTorch does not hold, the card's bytes); None without a card in use."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return None
    index = getattr(device, "index", None) if getattr(device, "type", None) == "cuda" else None
    try:
        free, total = torch.cuda.mem_get_info(index)
        return max(0, total - free - torch.cuda.memory_reserved(index)), total
    except RuntimeError:
        return None


def out_of_card_memory(exc: BaseException, first: str, device: Any = None) -> tuple[str, str] | None:
    """(message, hint) when the card ran out of memory while other programs hold a good part of it; None otherwise."""
    name = type(exc).__name__
    if name not in ("OutOfMemoryError", "ModelOutOfMemory") or (use := card_use(device)) is None:
        return None
    others, total = use
    if others * OTHERS_SHARE < total:
        return None
    what = first.rstrip(".") if name == "ModelOutOfMemory" else "The graphics card is out of memory"
    return (f"{what}. Other programs are using {others / 2**30:.1f} GB of the card's {total / 2**30:.0f} GB",
            "Close the other program, or wait until it is done, and run again.")


def kind_of(exc: BaseException) -> str:
    if isinstance(exc, g.Cancelled):
        return "cancelled"
    if isinstance(exc, Stopped):
        return "held"
    if is_out_of_memory(exc):
        return "out_of_memory"
    if isinstance(exc, g.UserError):
        return "invalid_input"
    if isinstance(exc, (g.Dependency, ImportError)):
        return "dependency"
    if isinstance(exc, g.ModelLoadError):
        return "model_load"
    if isinstance(exc, (g.Unsupported, NotImplementedError)):
        return "unsupported"
    if isinstance(exc, p.ProtocolError):
        return "protocol"
    return "internal"


def error_info(exc: BaseException, *, detail: bool = True, device: Any = None) -> p.ErrorInfo:
    """What the host shows; `device`: the accelerator of the call, for what other programs hold of it."""
    kind, hint = kind_of(exc), None
    text = str(exc).strip()
    first = text.partition("\n")[0].rstrip()
    if kind in ("internal", "dependency") and not isinstance(exc, g.Dependency):
        message = f"{type(exc).__name__}: {first}" if first else type(exc).__name__
    else:
        message = first or type(exc).__name__
    if kind == "out_of_memory":
        free_memory_after_oom()
        if named := out_of_card_memory(exc, first, device):
            message, hint = named
    if not detail:
        more = None
    elif kind == "invalid_input":  # no traceback for what the user can fix: only the rest of what the node said
        more = (text if len(message) > MESSAGE_LIMIT else text[len(first):].strip())[:DETAIL_LIMIT] or None
    else:  # ends with the whole text of the error
        more = "".join(traceback.format_exception(exc))[-DETAIL_LIMIT:]
    return p.ErrorInfo(kind=kind, message=message[:MESSAGE_LIMIT], detail=more, hint=hint or HINTS.get(kind))
