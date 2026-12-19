"""Prints the public Python API of Graft, one name per entry, sorted: the SDK (`graft`) and the toolkit (`graft_core.toolkit.*`).

    python tools/public_api.py [module ...]

Run it in an environment with torch and the core pack's dependencies, with the SDK and `graft-core-nodes/src` on PYTHONPATH (the script
adds this checkout's). The output holds names, parameters, annotations, defaults, fields and methods; it does not depend on the machine,
so two versions can be compared line by line. `surface()` gives the same as data, for tools/freeze.py. `--check` lists public names without
a docstring or a full signature."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import inspect
import pkgutil
import re
import sys
import types
import typing
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (ROOT / "python/graft-sdk/src", ROOT / "python/plugins/graft-core-nodes/src")
REACHED = "types they take and return"
_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


def modules() -> list[str]:
    """`graft` and the toolkit's modules."""
    toolkit = importlib.import_module("graft_core.toolkit")
    return ["graft", *sorted(f"graft_core.toolkit.{m.name}" for m in pkgutil.iter_modules(toolkit.__path__))]


def annotation(value: Any) -> str:
    """The type as written, without the quotes of a forward reference."""
    text = value if isinstance(value, str) else inspect.formatannotation(value)
    return text if "Literal[" in text else text.replace("'", "").replace('"', "")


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


def parameters(fn: Any, *, bound: bool = False) -> dict[str, str]:
    """Each parameter with `type = default`, in order; `*` stands before those taken by keyword only. `bound`: without self or cls."""
    out: dict[str, str] = {}
    for i, p in enumerate(inspect.signature(fn).parameters.values()):
        if bound and i == 0:
            continue
        if p.kind is p.KEYWORD_ONLY and not any(name.startswith("*") for name in out):
            out["*"] = ""
        text = "" if p.annotation is p.empty else annotation(p.annotation)
        name = {p.VAR_POSITIONAL: "*", p.VAR_KEYWORD: "**"}.get(p.kind, "") + p.name
        out[name] = text if p.default is p.empty else f"{text} = {default(p.default)}".strip()
    return out


def function(fn: Any, *, bound: bool = False) -> dict[str, Any]:
    back = inspect.signature(fn).return_annotation
    return {"def": parameters(fn, bound=bound)} | ({} if back is inspect.Signature.empty else {"returns": annotation(back)})


def constant(value: Any) -> dict[str, Any]:
    if isinstance(value, (str, int, float)) or value is None:
        return {"value": value}
    if isinstance(value, (tuple, list, set, frozenset)):
        return {"value": [v if isinstance(v, (str, int, float)) else default(v) for v in value]}
    if isinstance(value, dict):
        return {"value": {str(k): v if isinstance(v, (str, int, float)) else default(v) for k, v in value.items()}}
    return {"type": type(value).__name__}


def shape(value: Any) -> dict[str, Any]:
    """A public name as data: `def` with its parameters, `class` with its bases, constructor and members, `value` or `type`."""
    if not isinstance(value, type):
        return function(value) if callable(value) and hasattr(value, "__name__") else constant(value)
    out: dict[str, Any] = {"class": [b.__name__ for b in value.__bases__ if b is not object]}
    fields = {f.name for f in dataclasses.fields(value)} if dataclasses.is_dataclass(value) else set()
    if fields or ("__init__" in vars(value) and not is_protocol(value)):
        out |= ({"dataclass": True} if fields else {}) | {"new": parameters(value)}
    found: dict[str, Any] = {}
    for base in reversed(value.__mro__):
        if base.__module__.split(".")[0] in ("graft", "graft_core"):
            found |= {k: {"type": annotation(v)} for k, v in vars(base).get("__annotations__", {}).items() if not k.startswith("_")}
    for key, member in members(value):
        if key in found:
            continue
        if isinstance(member, property):
            found[key] = {"type": annotation(inspect.signature(member.fget).return_annotation)}
        elif isinstance(member, (staticmethod, classmethod)):
            found[key] = function(member.__func__, bound=isinstance(member, classmethod)) | {"bound": type(member).__name__}
        else:
            found[key] = function(member, bound=True) if callable(member) else constant(member)
    found = {k: v for k, v in sorted(found.items()) if k not in fields}  # `new` has them
    return out | ({"members": found} if found else {})


def promised(name: str, value: Any) -> dict[str, Any]:
    """The shape of a name in `__all__`. Of the version the promise is that it is there: its value changes with every release."""
    return {"type": type(value).__name__} if name == "__version__" else shape(value)


def annotations(value: Any) -> Iterator[tuple[str, dict[str, Any]]]:
    """Each annotation of a function or of the members of a class of ours, with the names it was written with."""
    if isinstance(value, type):
        for base in value.__mro__:
            if ours(base):
                names = vars(sys.modules[base.__module__])
                yield from ((annotation(v), names) for k, v in vars(base).get("__annotations__", {}).items() if not k.startswith("_"))
        for _, member in members(value):
            yield from annotations(getattr(member, "fget", None) or getattr(member, "__func__", member))
        if "__init__" in vars(value):
            yield from annotations(vars(value)["__init__"])
    elif isinstance(fn := inspect.unwrap(value) if callable(value) else None, types.FunctionType):
        yield from ((annotation(v), fn.__globals__) for v in fn.__annotations__.values())


def reached(named: dict[int, Any]) -> dict[str, list[type]]:
    """Types of ours that the public names take or return without being public names themselves: a plugin gets them and reads them."""
    found: dict[str, list[type]] = {}
    left = list(named.values())
    while left:
        for text, names in annotations(left.pop()):
            for word in re.findall(r"[A-Za-z_][\w.]*", text):
                head, *rest = word.split(".")
                value = names.get(head)
                for part in rest:
                    value = getattr(value, part, None)
                kinds = [t for t in (typing.get_args(value) if isinstance(value, types.UnionType) else [value]) if ours(t) and id(t) not in named]
                if kinds and kinds[0].__name__ not in found:
                    found[kinds[0].__name__] = kinds
                    left += kinds
    return dict(sorted(found.items()))


def ours(value: Any) -> bool:
    return isinstance(value, type) and value.__module__.split(".")[0] in ("graft", "graft_core")


def common(kinds: list[type]) -> dict[str, Any]:
    """The shape of a type; of several that stand for one another, what they all have."""
    first, *others = [shape(kind) for kind in kinds]
    names = [o.get("new", {}) | o.get("members", {}) for o in others]  # a field of one may be a property of the other
    return {part: {k: v for k, v in has.items() if all(k in n for n in names)} if isinstance(has, dict) else has for part, has in first.items()}


def surface() -> dict[str, dict[str, Any]]:
    loaded = {name: importlib.import_module(name) for name in modules()}
    out = {name: {key: promised(key, getattr(module, key)) for key in public(module)} for name, module in loaded.items()}
    named = {id(v): v for module in loaded.values() for v in (getattr(module, key) for key in public(module))}
    return out | {REACHED: {name: common(kinds) for name, kinds in reached(named).items()}}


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
