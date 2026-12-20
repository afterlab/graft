"""Who registered a name: the string keys of the registries a plugin can reach (sampler hooks, extras of a conditioning, text recipes, VAEs,
families and what is registered for a family).

A name without a dot belongs to Graft's packs; a plugin's names start with its own name or its package's. `graft check` refuses a name that
says neither. The app refuses only a clash: the second package that registers a name gets an error that names both, so the worker leaves
that plugin out and serves the others. Graft's packs load first."""

from __future__ import annotations

import sys

_TAKEN: dict[tuple[str, str], str] = {}  # (what it is, the name) -> the package that registered it


def claim(what: str, name: str, *, same: bool = False) -> None:
    """Called by a `register_...` function: the package that calls *it* takes `name`. `same`: what it registers is what is there already,
    which nobody needs to own twice."""
    package = str(sys._getframe(2).f_globals.get("__name__", "")).partition(".")[0]
    owner = _TAKEN.setdefault((what, name), package)
    if owner != package and not same:
        raise ValueError(f"{what} {name!r} is registered by both {owner} and {package}, and the first one keeps it. "
                         f"The names {package} registers must start with the plugin's name or with {package + '.'!r}")


def taken() -> dict[tuple[str, str], str]:
    """Every name with the package that registered it (a copy)."""
    return dict(_TAKEN)
