"""Taking back what a plugin registered before it failed to load.

Nodes, loaders, opaque classes, model rules, recipes and families sit in module-level dicts, lists and sets of the SDK
and of the plugins loaded so far. A snapshot copies them (and the globals of those modules) before a plugin is
imported. After a failure they get their old content back in place, and the modules of plugins imported since are
forgotten, so a plugin that needs one of them imports it, and registers its things, again."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable
from typing import Any, NamedTuple

_TABLES = (dict, list, set)
_NESTED = 2  # a table of tables is copied too: the declarations are lists in a dict


class Snapshot(NamedTuple):
    names: frozenset[str]  # every module loaded then
    path: list[str]
    globals: list[tuple[dict[str, Any], dict[str, Any]]]  # (a module's globals, a copy)
    tables: list[tuple[Any, Any]]  # (a table, a copy)


def _items(table: Any) -> list[Any]:
    return [x for pair in table.items() for x in pair] if type(table) is dict else list(table)


def _same(a: Any, b: Any) -> bool:
    x, y = _items(a), _items(b)
    return len(x) == len(y) and all(i is j for i, j in zip(x, y))


class Registrations:
    """The modules that take registrations: the SDK and every plugin under `roots`."""

    def __init__(self, roots: Iterable[str]) -> None:
        paths = {os.path.join(p, "") for r in roots for p in (os.path.abspath(r), os.path.realpath(r))}
        self._roots = tuple(os.path.normcase(p) for p in paths)
        self._seen: set[str] = set()
        self._modules: dict[str, dict[str, Any]] = {}

    def _takes_part(self, name: str) -> bool:
        if name.partition(".")[0] == "graft" or name == "graft_worker.preview":
            return True
        scope = getattr(sys.modules.get(name), "__dict__", {})
        where = scope.get("__file__") or next(iter(scope.get("__path__") or ()), "")
        return isinstance(where, str) and os.path.normcase(where).startswith(self._roots)

    def snapshot(self) -> Snapshot:
        names = frozenset(sys.modules)
        self._modules.update({n: vars(sys.modules[n]) for n in names - self._seen if self._takes_part(n)})
        self._seen |= names
        found: dict[int, tuple[Any, Any]] = {}

        def copy(value: Any, depth: int) -> None:
            if type(value) not in _TABLES or id(value) in found or value is sys.modules:
                return
            found[id(value)] = (value, value.copy())
            if depth < _NESTED:
                for item in value.values() if type(value) is dict else value:
                    copy(item, depth + 1)

        for scope in self._modules.values():
            for name, value in scope.items():
                if not name.startswith("__"):
                    copy(value, 1)
        return Snapshot(names, list(sys.path), [(s, dict(s)) for s in self._modules.values()], list(found.values()))

    def restore(self, snapshot: Snapshot) -> None:
        for name in [n for n in sys.modules if n not in snapshot.names and self._takes_part(n)]:
            del sys.modules[name]
        sys.path[:] = snapshot.path
        for scope, before in snapshot.globals:
            for name in scope.keys() - before.keys():
                del scope[name]
            scope.update(before)
        for table, before in snapshot.tables:
            if not _same(table, before):
                table.clear()
                table.extend(before) if type(table) is list else table.update(before)
