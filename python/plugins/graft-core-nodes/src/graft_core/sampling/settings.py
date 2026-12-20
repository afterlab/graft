"""Settings: what nodes put on a model or a conditioning for the sampler to apply, and the one place where a setting that did
nothing is named.

A setting never acts in silence and never stops a run because it cannot act: `tell` writes one warning per run, which the window
shows on the node. A run is refused only where its result would be broken.

- A model carries settings as sampler hooks (`extensions.with_hook`) and as descriptor keys the samplers read themselves
  (`sampling`, `attention`, `compile`), which `note` writes down beside them; a conditioning carries them as extras with a registered
  extension. `on_model` and `on_entries` list both, so a new setting is in every list by itself.
- `Ledger`: one sampler run's hooks and extensions, and which of them changed something (`report` names the others).
- `unread`: for a node with a sampler of its own, which does not go through `sampling.run.sample`.
"""

from __future__ import annotations

import weakref
from collections.abc import Iterable
from typing import Any

import graft as g

from graft_core.sampling import extensions

KEY = "settings"  # descriptor: {name: {"title": ..., "value": ...}}
STEPS = ("mix", "guide")  # methods that change the result by what they return
CALLS = ("kwargs", "entry_weights", "noise", "sigmas", "_cfg", "model_call")  # methods that act when the sampler calls them
_told: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def tell(ctx: g.Context, text: str) -> None:
    """One warning on the node and in the log, however often a run comes to it (a tiled upscale samples once per tile)."""
    try:
        said = _told.setdefault(ctx, set())
    except TypeError:  # a context that cannot be referenced weakly: no memory of what was said
        said = set()
    if text not in said:
        said.add(text)
        ctx.log.warning("%s", text)


def did_nothing(ctx: g.Context, title: str, why: str, instead: str = "") -> None:
    """The one form of the message: what did nothing, why, and what to do instead."""
    tell(ctx, f"{title} did nothing in this run: {why}." + (f" {instead}" if instead else ""))


def note(descriptor: dict[str, Any], name: str, title: str, value: Any) -> dict[str, Any]:
    """`descriptor` with a setting written down that a node made in one of its keys (`name`: "attention", "compile", "sampling...")."""
    return {**descriptor, KEY: {**(descriptor.get(KEY) or {}), name: {"title": title, "value": value}}}


def on_model(descriptor: dict[str, Any]) -> dict[str, tuple[str, Any]]:
    """The settings on a model, `{name: (title, value)}`: its sampler hooks and what `note` wrote down."""
    out = {str(h.get("id")): (extensions.hook_title(str(h.get("id"))), {k: v for k, v in h.items() if k != "id"})
           for h in extensions.hooks_of(descriptor)}
    out.update({name: (str(s["title"]), s.get("value")) for name, s in (descriptor.get(KEY) or {}).items()})
    return out


def on_entries(rows: Iterable[Any]) -> dict[str, str]:
    """The settings on conditioning entries, `{extras key: title}`."""
    return {k: extensions.title_of(k) for k in extensions.keys_in(list(rows))}


def unread(ctx: g.Context, *values: Any, reads: Iterable[str] = ()) -> None:
    """For a node that runs a network without the shared sampler: names every setting on the models and conditionings it was given
    (None is left out) that it does not read. `reads` are the names it does read ("attention", "compile", a hook id, an extras key)."""
    found: dict[str, str] = {}
    for value in values:
        if isinstance(value, g.ModelHandle):
            found.update({name: title for name, (title, _) in on_model(value.descriptor).items()})
        elif isinstance(value, g.ConditioningValue):
            found.update(on_entries(value.entries))
    left = [title for name, title in found.items() if name not in set(reads)]
    if left:
        it, do = ("it", "does") if len(left) == 1 else ("them", "do")
        tell(ctx, f"{_list(left)} {do} nothing here: this node runs the model with a sampler of its own, which does not read {it}. Take {it} out.")


def _list(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


class Ledger:
    """What the hooks and extensions of one run did. The sampler marks them; `report` names the ones without an effect."""

    def __init__(self, ctx: g.Context) -> None:
        self.ctx = ctx
        self.built: list[tuple[Any, str]] = []
        self.acted: set[int] = set()
        self.behind: dict[int, str] = {}  # a `mix` another one went before: that one's title
        self.rescaled = False

    def add(self, ext: Any, title: str) -> None:
        self.built.append((ext, title))

    def title(self, ext: Any) -> str:
        return next((t for e, t in self.built if e is ext), type(ext).__name__)

    def mark(self, ext: Any) -> None:
        self.acted.add(id(ext))

    def called(self, exts: Iterable[Any]) -> None:
        """The sampler called a method of these that acts by being called. One that also has a `mix` or a `guide` is judged by that."""
        for e in exts:
            if not any(callable(getattr(e, m, None)) for m in STEPS):
                self.mark(e)

    def installed(self, ext: Any) -> None:
        """Installing is the effect of an extension that has nothing else (FreeU)."""
        if not any(callable(getattr(ext, m, None)) for m in (*STEPS, *CALLS)):
            self.mark(ext)

    def report(self, one_pass: str | None) -> None:
        """Names every extension that changed nothing. `one_pass`: why the run had no negative side, if it had none."""
        for ext, title in self.built:
            idle = getattr(ext, "idle", None)
            why = idle() if callable(idle) else None
            if why is None and id(ext) not in self.acted:  # "": nothing to say
                if id(ext) in self.behind:
                    why = f"{self.behind[id(ext)]} sets the CFG formula, and only one can"
                elif one_pass and any(callable(getattr(ext, m, None)) for m in STEPS):
                    why = one_pass
                else:
                    why = "the sampler found nothing in it to apply to this model"
            if why:
                said = why.endswith(".")  # `idle` gave its own advice
                did_nothing(self.ctx, title, why.removesuffix("."), "" if said or why == one_pass else "Take it out, or use it with another model.")
