"""Model residency: how long a loaded model stays in the worker. Every loader declares it the same way:

    @lx.node(..., inputs=[..., lx.residency_input()])
    def load(ctx, file, residency="auto"):
        descriptor = lx.with_residency({...}, residency)
        ctx.models.get(key, load=..., residency=residency)

- `auto`: the model manager places and evicts the model as it sees fit (the default).
- `keep_loaded`: stays loaded across runs. It is never dropped from the worker, Free VRAM skips it, it leaves the
  accelerator only when a call cannot fit otherwise, and its worker skips the idle shutdown. Unload Model and
  Unload All Models still drop it.
- `unload_after_use`: the engine unloads it once the last node of the run that uses it has finished.

The descriptor carries the choice, so a worker that rebuilds the model from its descriptor (after a restart, or
for a downstream node of a cached run) applies it too.
"""

from __future__ import annotations

from typing import Any

from graft.decl import In

RESIDENCY = ("auto", "keep_loaded", "unload_after_use")
PORT = "residency"


def residency_input(default: str = "auto") -> In:
    """The `residency` input of a loader node: auto | keep_loaded | unload_after_use."""
    if default not in RESIDENCY:
        raise ValueError(f"residency must be one of {', '.join(RESIDENCY)}, got {default!r}")
    return In(PORT, "String", default=default, choices=list(RESIDENCY), label="Residency", advanced=True,
              description="auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). "
                          "unload_after_use: unloaded once the last node of the run that uses it has finished.")


def residency_of(value: Any) -> str:
    """A residency value from an input or a descriptor (`None` and `""` are `auto`; spaces read as `_`)."""
    if value is None or value == "":
        return "auto"
    name = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    if name not in RESIDENCY:
        raise ValueError(f"residency must be one of {', '.join(RESIDENCY)}, got {value!r}")
    return name


def with_residency(descriptor: dict[str, Any], residency: Any) -> dict[str, Any]:
    """The descriptor with its residency set (left out for `auto`, so existing descriptors and keys stay as they are)."""
    out = {k: v for k, v in descriptor.items() if k != PORT}
    name = residency_of(residency)
    if name != "auto":
        out[PORT] = name
    return out
