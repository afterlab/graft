"""Model-patch hook points (docs/contracts/families.md, "Patches"). Owner after C0: the SMP lane.

A network calls `point(name, hidden, ctx)` at the places its `FamilySpec.patch_points` declares
(`"<arch>.block.<i>.post"`, `"<arch>.pre_blocks"`) and runs its transformer block loop through
`run_blocks(name, hidden, ctx, blocks)` (which adds the point `"<name>.pre"` before the loop). Both are no-ops until a
patch is attached (`attach`), so a network that
calls them computes exactly what a plain loop computes. Patches attach through the sampler's extension seam
(`sampling.extensions`); the attachment and the `model_patch` loader are SMP S3's.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PatchContext:
    """What a patch sees at a hook point: the model time, the conditioning entries of this call and free-form extras
    (block index, token layout)."""

    t: Any = None
    entries: list[Any] = field(default_factory=list)
    extras: dict[str, Any] = field(default_factory=dict)


Patch = Callable[[Any, PatchContext], Any]  # (hidden, ctx) -> hidden
Runner = Callable[[str, Any, PatchContext, list[Any], Callable[[Any, Any, int], Any]], Any]

_local = threading.local()


def _patches() -> dict[str, list[Patch]]:
    if not hasattr(_local, "patches"):
        _local.patches = {}
    return _local.patches


def attach(name: str, patch: Patch) -> Callable[[], None]:
    """Attach a patch to a hook point for this thread; returns the detach function."""
    items = _patches().setdefault(name, [])
    items.append(patch)

    def detach() -> None:
        if patch in items:
            items.remove(patch)
        if not items:
            _patches().pop(name, None)

    return detach


def attached() -> bool:
    """Whether any patch is attached for this thread: it can read whatever a call was given (`PatchContext.extras`)."""
    return bool(_patches())


def point(name: str, hidden: Any, ctx: PatchContext | None = None) -> Any:
    """Run the patches attached at `name` in order (none attached: `hidden` is returned as it is)."""
    items = _patches().get(name)
    if not items:
        return hidden
    ctx = ctx or PatchContext()
    for patch in list(items):
        hidden = patch(hidden, ctx)
    return hidden


def _call(block: Any, hidden: Any) -> Any:
    return block(*hidden) if isinstance(hidden, tuple) else block(hidden)


_runner: dict[str, Runner] = {}


def set_runner(name: str, runner: Runner | None) -> None:
    """Replace the block loop of `name` (a step cache runs block 0, then skips the rest); None restores the default.
    `name = "*"` is the fallback for every name without a runner of its own."""
    if runner is None:
        _runner.pop(name, None)
    else:
        _runner[name] = runner


def run_blocks(name: str, hidden: Any, ctx: PatchContext | None, blocks: Iterable[Any],
               call: Callable[[Any, Any, int], Any] | None = None) -> Any:
    """Run every block in order, calling `point(f"{name}.block.{i}.post", ...)` after each. `hidden` may be a tuple
    (dual-stream DiTs); `call(block, hidden, i)` runs one block (default: `block(*hidden)` or `block(hidden)`).

    Before the loop, patches attached at `f"{name}.pre"` see the loop's input with `ctx.extras["block_call"]` set to the
    loop's `call`, so a patch can run blocks of its own exactly as the network runs its own (same masks, RoPE and
    modulation: control branches of Fun ControlNet Union)."""
    blocks = list(blocks)
    step = call or (lambda block, h, _i: _call(block, h))
    if f"{name}.pre" in _patches():
        ctx = ctx or PatchContext()
        ctx.extras["block_call"] = step
        hidden = point(f"{name}.pre", hidden, ctx)
    runner = _runner.get(name) or _runner.get("*")
    if runner is not None:
        return runner(name, hidden, ctx or PatchContext(), blocks, step)
    for i, block in enumerate(blocks):
        hidden = step(block, hidden, i)
        hidden = point(f"{name}.block.{i}.post", hidden, ctx)
    return hidden


__all__ = ["Patch", "PatchContext", "attach", "attached", "point", "run_blocks", "set_runner"]
