"""Prints the public Python API of Graft, one name per entry, sorted: the SDK (`graft`) and the toolkit (`graft_core.toolkit.*`).

    python tools/public_api.py [module ...]

Run it in an environment with torch and the core pack's dependencies, with the SDK and `graft-core-nodes/src` on PYTHONPATH (the script
adds this checkout's). The output holds names, parameters, annotations, defaults, fields and methods; it does not depend on the
machine, so two versions can be compared line by line. `--check` lists public names without a docstring or a full signature."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import inspect
import pkgutil
import re
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (ROOT / "python/graft-sdk/src", ROOT / "python/plugins/graft-core-nodes/src")
_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


def modules() -> list[str]:
    """`graft` and the toolkit's modules."""
    toolkit = importlib.import_module("graft_core.toolkit")
    return ["graft", *sorted(f"graft_core.toolkit.{m.name}" for m in pkgutil.iter_modules(toolkit.__path__))]


def annotation(value: Any) -> str:
    return value if isinstance(value, str) else inspect.formatannotation(value)


def default(value: Any) -> str:
    if isinstance(value, (types.FunctionType, type)):
        return f"<{value.__name__}>"
    return _ADDRESS.sub("", repr(value)).replace(str(ROOT), "")


def signature(fn: Any) -> str:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return "(...)"
    parts, star = [], False
    for p in sig.parameters.values():
        if p.kind is p.KEYWORD_ONLY and not star:
            parts.append("*")
            star = True
        star = star or p.kind is p.VAR_POSITIONAL
        text = {p.VAR_POSITIONAL: "*", p.VAR_KEYWORD: "**"}.get(p.kind, "") + p.name
        if p.annotation is not p.empty:
            text += f": {annotation(p.annotation)}"
        if p.default is not p.empty:
            text += f" = {default(p.default)}"
        parts.append(text)
    back = "" if sig.return_annotation is sig.empty else f" -> {annotation(sig.return_annotation)}"
    return f"({', '.join(parts)}){back}"


def members(cls: type) -> Iterator[tuple[str, Any]]:
    """The public members a class of ours defines, its bases' included (the standard library's and torch's are not)."""
    seen: dict[str, Any] = {}
    for base in reversed(cls.__mro__):
        if base.__module__.split(".")[0] in ("graft", "graft_core"):
            seen |= {k: v for k, v in vars(base).items() if not k.startswith("_") or k == "__call__"}
    yield from sorted(seen.items())


def is_protocol(cls: type) -> bool:
    return bool(vars(cls).get("_is_protocol"))


def describe(name: str, value: Any) -> Iterator[str]:
    if isinstance(value, type):
        bases = ", ".join(b.__name__ for b in value.__bases__ if b is not object)
        yield f"class {name}({bases})" if bases else f"class {name}"
        fields = {f.name: f for f in dataclasses.fields(value)} if dataclasses.is_dataclass(value) else {}
        if fields:
            yield f"    {signature(value).removesuffix(' -> None')}"
        elif "__init__" in vars(value) and not is_protocol(value):
            yield f"    {signature(value)}"
        hints = {k: v for b in reversed(value.__mro__) if b.__module__.split(".")[0] in ("graft", "graft_core") for k, v in vars(b).get("__annotations__", {}).items()}
        for key in sorted(k for k in hints if k not in fields and not k.startswith("_")):
            yield f"    {key}: {annotation(hints[key])}"
        for key, member in members(value):
            if key in fields or key in hints:
                continue
            if isinstance(member, property):
                yield f"    {key}: property{signature(member.fget).removeprefix('(self)')}"
            elif isinstance(member, (staticmethod, classmethod)):
                yield f"    {type(member).__name__} {key}{signature(member.__func__)}"
            elif callable(member):
                yield f"    def {key}{signature(member)}"
            else:
                yield f"    {key} = {default(member)}"
    elif isinstance(value, types.ModuleType):
        yield f"module {name}"
        public = getattr(value, "__all__", None) or [k for k, v in vars(value).items() if not k.startswith("_") and getattr(v, "__module__", "") == value.__name__]
        for key in sorted(public):
            yield from (f"    {line}" for line in describe(key, getattr(value, key)))
    elif callable(value) and hasattr(value, "__name__"):
        yield f"def {name}{signature(value)}"
    else:
        yield f"{name}: {type(value).__name__} = {default(value)}" if isinstance(value, (str, int, float, tuple, list, dict)) else f"{name}: {type(value).__name__}"


def public(module: types.ModuleType) -> list[str]:
    return sorted(module.__all__)


def unfinished(name: str, value: Any) -> Iterator[str]:
    """What a public name lacks: a docstring, a type."""
    ours = getattr(value, "__module__", "").split(".")[0] in ("graft", "graft_core")
    if isinstance(value, types.ModuleType) or not callable(value) or not ours:
        return
    doc = value.__dict__.get("__doc__") if isinstance(value, type) else value.__doc__
    if not doc or (dataclasses.is_dataclass(value) and doc.startswith(f"{value.__name__}(")):
        yield f"{name}: no docstring"
    functions = {name: value}
    if isinstance(value, type):
        functions = {f"{name}.{key}": getattr(member, "fget", None) or getattr(member, "__func__", member) for key, member in members(value)}
        if not dataclasses.is_dataclass(value) and not is_protocol(value) and "__init__" in vars(value):
            functions[f"{name}.__init__"] = vars(value)["__init__"]
    for key, fn in functions.items():
        if not isinstance(inspect.unwrap(fn), types.FunctionType):
            continue
        sig = inspect.signature(fn)
        bare = [p.name for i, p in enumerate(sig.parameters.values()) if p.annotation is p.empty and (i or not isinstance(value, type))]
        if bare:
            yield f"{key}: no type for {', '.join(bare)}"
        if sig.return_annotation is sig.empty and not key.endswith(".__init__"):
            yield f"{key}: no return type"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("modules", nargs="*", help="only these modules")
    parser.add_argument("--check", action="store_true", help="list names without a docstring or types; exit 1 when there are any")
    args = parser.parse_args()
    sys.path[:0] = [str(p) for p in SOURCES]
    problems = []
    for mod in args.modules or modules():
        module = importlib.import_module(mod)
        if not args.check:
            print(f"# {mod}")
        for name in public(module):
            value = getattr(module, name)
            if args.check:
                problems += [f"{mod}.{line}" for line in unfinished(name, value)]
            else:
                print("\n".join(describe(name, value)))
        if not args.check:
            print()
    print("\n".join(problems), end="\n" if problems else "")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
