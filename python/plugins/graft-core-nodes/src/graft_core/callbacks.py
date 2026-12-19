"""How Graft calls a function that a plugin registered (a VAE's `encode`, a family's `adapter`, a guide mapper, ...).

What Graft 0.1.0 passes stays as it is. An argument that a later 0.1.x adds goes by keyword, and only to a function that names it (or
takes `**kwargs`), so a function written before it runs on as it did (docs/contracts/README.md, "Functions a plugin hands to Graft")."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any


def named(fn: Callable[..., Any], **later: Any) -> dict[str, Any]:
    """Those of `later`, the arguments added since the first form of this call, that `fn` takes: `fn(x, **named(fn, chunk=8))`."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):  # a builtin without a signature
        return {}
    if any(p.kind is p.VAR_KEYWORD for p in params):
        return later
    takes = {p.name for p in params if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD)}
    return {name: value for name, value in later.items() if name in takes}
