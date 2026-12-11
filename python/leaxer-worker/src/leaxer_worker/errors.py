"""Exception → protocol `ErrorInfo`. Exceptions map to error kinds: OutOfMemoryError → out_of_memory
(after emptying the cache), leaxer.Cancelled → cancelled, leaxer.UserError → invalid_input,
ImportError / leaxer.Dependency → dependency, leaxer.ModelLoadError → model_load, leaxer.Unsupported →
unsupported, anything else → internal with the traceback as detail."""

from __future__ import annotations

import gc
import sys
import traceback

import leaxer as lx

from leaxer_worker import _protocol as p

DETAIL_LIMIT = 6000
HINTS: dict[str, str] = {
    "out_of_memory": "Lower the resolution or batch size, or choose a memory mode that offloads models.",
    "dependency": "The node's environment lacks a package; update or repair the environment.",
    "model_load": "Check that the model file is complete and matches the loader.",
}


class ValueMissing(Exception):
    """An input refers to a resident value this worker no longer holds (it restarted or released it)."""


def is_out_of_memory(exc: BaseException) -> bool:
    return isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError"


def free_memory_after_oom() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def kind_of(exc: BaseException) -> str:
    if isinstance(exc, lx.Cancelled):
        return "cancelled"
    if is_out_of_memory(exc):
        return "out_of_memory"
    if isinstance(exc, lx.UserError):
        return "invalid_input"
    if isinstance(exc, (lx.Dependency, ImportError)):
        return "dependency"
    if isinstance(exc, lx.ModelLoadError):
        return "model_load"
    if isinstance(exc, (lx.Unsupported, NotImplementedError)):
        return "unsupported"
    if isinstance(exc, p.ProtocolError):
        return "protocol"
    return "internal"


def error_info(exc: BaseException, *, detail: bool = True) -> p.ErrorInfo:
    kind = kind_of(exc)
    if kind == "out_of_memory":
        free_memory_after_oom()
    text = str(exc).strip().splitlines()
    first = text[0] if text else ""
    if kind in ("internal", "dependency") and not isinstance(exc, lx.Dependency):
        message = f"{type(exc).__name__}: {first}" if first else type(exc).__name__
    else:
        message = first or type(exc).__name__
    trace = "".join(traceback.format_exception(exc))[-DETAIL_LIMIT:] if detail and kind != "invalid_input" else None
    return p.ErrorInfo(kind=kind, message=message[:300], detail=trace, hint=HINTS.get(kind))
