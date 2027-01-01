"""Prints the public Python API of Graft, one name per entry, sorted: the SDK (`graft`) and the toolkit (`graft_core.toolkit.*`).

    python tools/public_api.py [module ...]

Run it in an environment with torch and the core pack's dependencies, with the SDK and `graft-core-nodes/src` on PYTHONPATH (the script
adds this checkout's). The output holds names, parameters, annotations, defaults, fields and methods; it does not depend on the machine,
so two versions can be compared line by line. A name that is provisional (the module's `PROVISIONAL`) is marked. `surface()` and
`provisional_surface()` give the same as data, for tools/freeze.py. `--check` lists public names without a docstring or a full signature."""

from __future__ import annotations

import argparse
import ast
import builtins
import dataclasses
import functools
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


def annotations(value: Any, skip: frozenset[str] = frozenset()) -> Iterator[tuple[str, dict[str, Any]]]:
    """Each annotation of a function or of the members of a class of ours, but for those in `skip`, with the names it was written with."""
    if isinstance(value, type):
        for base in value.__mro__:
            if ours(base):
                names = vars(sys.modules[base.__module__])
                yield from ((annotation(v), names) for k, v in vars(base).get("__annotations__", {}).items() if not k.startswith("_") and k not in skip)
        for key, member in members(value):
            if key not in skip:
                yield from annotations(getattr(member, "fget", None) or getattr(member, "__func__", member))
        if "__init__" in vars(value) and not dataclasses.is_dataclass(value):  # that of a dataclass repeats its fields
            yield from annotations(vars(value)["__init__"])
    elif isinstance(fn := inspect.unwrap(value) if callable(value) else None, types.FunctionType):
        yield from ((annotation(v), fn.__globals__) for v in fn.__annotations__.values())


ELSEWHERE = object()  # a name of another package


@functools.cache
def for_type_checkers(module: str) -> dict[str, Any]:
    """The names a module imports under `if TYPE_CHECKING:`: they are in its signatures, and not among its globals."""
    tree = ast.parse(Path(sys.modules[module].__file__).read_text(encoding="utf-8"))
    blocks = [n for n in tree.body if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == "TYPE_CHECKING"]
    found = [(getattr(i, "module", ""), a) for block in blocks for i in block.body if isinstance(i, (ast.Import, ast.ImportFrom)) for a in i.names]
    return {a.asname or a.name: getattr(importlib.import_module(source), a.name) if source.split(".")[0] in ("graft", "graft_core") else ELSEWHERE
            for source, a in found}


def written(text: str, names: dict[str, Any]) -> Iterator[tuple[str, Any]]:
    """What each name in an annotation stands for."""
    for word in re.findall(r"[A-Za-z_][\w.]*", text):
        head, *rest = word.split(".")
        value = names[head] if head in names else for_type_checkers(names["__name__"]).get(head)
        for part in rest:
            value = value if value is ELSEWHERE else getattr(value, part, None)
        yield word, value


def types_of(value: Any, names: dict[str, Any]) -> Iterator[list[type]]:
    """The types of ours behind a name in an annotation. An alias (`Reader = Callable[[Info], Result]`) stands for what it was made of; those
    of a union stand for one another."""
    if ours(value):
        yield [value]
    elif isinstance(value, (str, typing.ForwardRef)):
        for _, meant in written(getattr(value, "__forward_arg__", value), names):
            yield from types_of(meant, names)
    elif isinstance(value, list):
        for part in value:
            yield from types_of(part, names)
    elif parts := typing.get_args(value):
        if isinstance(value, types.UnionType) and (kinds := [p for p in parts if ours(p)]):
            yield kinds
            parts = tuple(p for p in parts if not ours(p))
        for part in parts:
            yield from types_of(part, names)


def reached(roots: list[tuple[Any, frozenset[str]]], named: dict[int, Any]) -> dict[str, list[type]]:
    """Types of ours that `roots` (each with the members to leave out) take or return without being public names themselves: a plugin gets
    them and reads them."""
    found: dict[str, list[type]] = {}
    left = list(roots)
    while left:
        for text, names in annotations(*left.pop()):
            for _, value in written(text, names):
                for kinds in types_of(value, names):
                    kinds = [k for k in kinds if id(k) not in named]
                    if kinds and kinds[0].__name__ not in found:
                        found[kinds[0].__name__] = kinds
                        left += [(k, frozenset()) for k in kinds]
    return dict(sorted(found.items()))


def ours(value: Any) -> bool:
    return isinstance(value, type) and value.__module__.split(".")[0] in ("graft", "graft_core")


def common(kinds: list[type]) -> dict[str, Any]:
    """The shape of a type; of several that stand for one another, what they all have."""
    first, *others = [shape(kind) for kind in kinds]
    names = [o.get("new", {}) | o.get("members", {}) for o in others]  # a field of one may be a property of the other
    return {part: {k: v for k, v in has.items() if all(k in n for n in names)} if isinstance(has, dict) else has for part, has in first.items()}


class Public:
    """The public names of every module, sorted into what is promised and what is provisional."""

    def __init__(self) -> None:
        self.modules = {name: importlib.import_module(name) for name in modules()}
        self.promised = {(m, key): getattr(module, key) for m, module in self.modules.items() for key in public(module)}
        self.provisional = {(m, key): getattr(module, key) for m, module in self.modules.items() for key in provisional(module) if "." not in key}
        self.named = {id(v): v for v in [*self.promised.values(), *self.provisional.values()]}

    def held_back(self, module: str, name: str) -> frozenset[str]:
        """The members of a promised class and the arguments of a promised function that are provisional: `FamilySpec.lora`, `node.references`."""
        return frozenset(key.partition(".")[2] for key in provisional(self.modules[module]) if key.startswith(name + "."))

    def roots(self) -> list[tuple[Any, frozenset[str]]]:
        return [(value, self.held_back(m, key)) for (m, key), value in self.promised.items()]


def without(shape: dict[str, Any], names: frozenset[str]) -> dict[str, Any]:
    return {part: {k: v for k, v in has.items() if k not in names} if part in ("def", "new", "members") else has for part, has in shape.items()} if names else shape


def surface(api: Public | None = None) -> dict[str, dict[str, Any]]:
    """What is promised, by module, and the types that those names take and return."""
    api = api or Public()
    out: dict[str, dict[str, Any]] = {name: {} for name in api.modules}
    for (m, key), value in api.promised.items():
        out[m][key] = without(promised(key, value), api.held_back(m, key))
    return out | {REACHED: {name: common(kinds) for name, kinds in reached(api.roots(), api.named).items()}}


def provisional_surface(api: Public | None = None) -> dict[str, dict[str, Any]]:
    """The same for what is provisional; a member of a promised class is there as `Class.member`, an argument of a promised function as
    `function.argument`."""
    api = api or Public()
    out: dict[str, dict[str, Any]] = {name: {} for name in api.modules}
    for name, module in api.modules.items():
        for key in provisional(module):
            cls, _, member = key.partition(".")
            if member:
                whole = shape(getattr(module, cls))
                given = whole.get("def") or whole.get("new", {})
                out[name][key] = {"type": given[member]} if member in given else whole["members"][member]
            else:
                out[name][key] = shape(getattr(module, key))
    everything = [(v, frozenset()) for v in api.named.values()]
    kept = reached(api.roots(), api.named)
    more = {name: common(kinds) for name, kinds in reached(everything, api.named).items() if name not in kept}
    return {name: names for name, names in (out | {REACHED: more}).items() if names}


def between(api: Public | None = None) -> list[str]:
    """Promised names that take or return something provisional: the promise would not hold for them."""
    api = api or Public()
    loose = {id(v): f"{m}.{key}" for (m, key), v in api.provisional.items() if isinstance(v, type)}
    out = []
    for (m, key), value in api.promised.items():
        seen: set[int] = set()
        left = [(value, api.held_back(m, key))]
        while left:
            for text, names in annotations(*left.pop()):
                for kind in (k for _, v in written(text, names) for kinds in types_of(v, names) for k in kinds if id(k) not in seen):
                    seen.add(id(kind))
                    if id(kind) in loose:
                        out.append(f"{m}.{key}: promised, but it takes or returns {loose[id(kind)]}, which is provisional")
                    elif id(kind) not in api.named:
                        left.append((kind, frozenset()))
    return out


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
    """The names that are promised."""
    return sorted(module.__all__)


def provisional(module: types.ModuleType) -> list[str]:
    """The names that work and may change in any release; `Class.member` is one of a promised class, `function.argument` of a function."""
    return sorted(getattr(module, "PROVISIONAL", ()))


def unguarded(value: Any) -> Iterator[str]:
    """Names in the signatures of `value` that the snapshots could not follow: unknown ones, and aliases that hide what they stand for."""
    for text, names in annotations(value):
        for word, meant in written(text if "Literal[" not in text else re.sub(r"Literal\[[^\]]*\]", "", text), names):
            if meant is None and not hasattr(builtins, word):
                yield f"{word} in a signature is nothing its module knows"
            elif (parts := typing.get_args(meant)) and not all(ours(p) for p in parts):
                yield f"{word} in a signature is an alias: write out what it stands for"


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
    yield from (f"{name}: {line}" for line in dict.fromkeys(unguarded(value)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("modules", nargs="*", help="only these modules")
    parser.add_argument("--check", action="store_true", help="list names without a docstring or types, and promised ones that rest on provisional ones; exit 1 when there are any")
    args = parser.parse_args()
    sys.path[:0] = [str(p) for p in SOURCES]
    problems = []
    for mod in args.modules or modules():
        module = importlib.import_module(mod)
        if not args.check:
            print(f"# {mod}")
        for name in [*public(module), *(n for n in provisional(module) if "." not in n)]:
            value = getattr(module, name)
            if args.check:
                problems += [f"{mod}.{line}" for line in unfinished(name, value)]
            else:
                print("\n".join(describe(name, value)) + ("" if name in module.__all__ else "    # provisional"))
        if not args.check:
            print("".join(f"# provisional: {name}\n" for name in provisional(module) if "." in name))
    if args.check:
        problems += between()
    print("\n".join(problems), end="\n" if problems else "")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
