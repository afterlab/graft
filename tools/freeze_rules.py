"""The rules of the 0.1.x promise (docs/contracts/README.md), as a comparison of a frozen surface with the one the code has now.

Adding is always fine. What an earlier plugin, workflow, script or agent relies on may not go, change its type, default or choices, or ask
for more. Each rule that is broken gives a :class:`Break`: what broke, whom it breaks and the right way to do it. tools/freeze.py
collects the surfaces; the shapes are the ones of its snapshot files."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

Json = dict[str, Any]

WORKFLOWS = "workflows saved by an earlier 0.1 release"
REACHED = "types they take and return"  # public_api.py: types that are no public names themselves
PLUGINS = "plugins built with an earlier 0.1.x SDK"
BOTH = "workflows saved by an earlier 0.1 release, and plugins that use it"
SCRIPTS = "scripts that call it"
AGENTS = "agents and MCP clients that call it"
READERS = "workflows, plugin manifests and edits written by an earlier 0.1 release"


@dataclass(frozen=True)
class Break:
    where: str
    what: str
    who: str
    how: str

    def __str__(self) -> str:
        return f"{self.where}: {self.what}\n    breaks: {self.who}\n    instead: {self.how}"


def top_level(text: str, sep: str) -> list[str]:
    """Split outside brackets and quotes: `dict[str, int] | None` at `|` gives two parts."""
    parts, depth, quote, start = [], 0, "", 0
    for i, ch in enumerate(text):
        if quote:
            quote = "" if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch in "[({<":
            depth += 1
        elif ch in "])}>" and text[i - 1 : i + 1] != "->":
            depth -= 1
        elif ch == sep and not depth:
            parts.append(text[start:i].strip())
            start = i + 1
    return [*parts, text[start:].strip()]


def bounds(old: Json, new: Json) -> Iterator[str]:
    """Values that were allowed and no longer are."""
    if new.get("min") is not None and (old.get("min") is None or new["min"] > old["min"]):
        yield f"the smallest value went up from {old.get('min', 'none')} to {new['min']}"
    if new.get("max") is not None and (old.get("max") is None or new["max"] < old["max"]):
        yield f"the largest value went down from {old.get('max', 'none')} to {new['max']}"


# --- nodes -------------------------------------------------------------------------------------------------------------------


def wider_port_type(old: str, new: str, *, constants: bool = True) -> bool:
    """Everything that fits a port of type `old` fits one of type `new`."""
    if old == new or (constants and (old, new) in {("Int", "Float"), ("Int", "Seed")}):
        return True
    a, b = re.fullmatch(r"(\w+)<(.*)>", old), re.fullmatch(r"(\w+)<(.*)>", new)
    if not a or not b or a[1] != b[1]:
        return False
    if a[1] == "List":
        return wider_port_type(a[2], b[2], constants=constants)
    if a[1] == "File":
        return b[2] == "*/*" or (b[2].endswith("/*") and a[2].startswith(b[2][:-1]))
    if a[1] in ("Model", "Clip", "Vae", "Conditioning", "Latent"):
        (var_a, _, bound_a), (var_b, _, bound_b) = a[2].partition(":"), b[2].partition(":")
        if var_a.strip() == var_b.strip():
            return not bound_b or within(bound_a.strip(), bound_b.strip())
        return not bound_a and not bound_b and within(a[2], b[2])
    return False


def within(arch: str, family: str) -> bool:
    return arch == family or arch.startswith(family + ".")


NEW_MAJOR = "raise the node to its next major version with a migration that keeps what old workflows mean"


def named(ports: Json, name: str) -> str | None:
    """The port that `name` means now."""
    return name if name in ports else next((k for k, p in ports.items() if name in p.get("aliases", [])), None)


def can_be_left_out(port: Json) -> bool:
    return bool(port.get("optional")) or port.get("default") is not None or (port.get("variadic") or [1])[0] == 0


def compare_input(where: str, old: Json, new: Json) -> Iterator[Break]:
    def broken(what: str, how: str = f"{NEW_MAJOR}, or add a new input beside this one") -> Break:
        return Break(where, what, WORKFLOWS, how)

    if not wider_port_type(old["type"], new["type"]):
        yield broken(f"the type changed from {old['type']} to {new['type']}")
    if "given" in old:  # a migration writes the value
        if old.get("default") not in (None, old["given"]):
            yield broken(f"the migration writes {old['given']!r}, but the old default was {old['default']!r}", "let the migration's add_input write the old default")
    else:
        if old.get("default") is not None and old["default"] != new.get("default"):
            yield broken(f"the default changed from {old['default']!r} to {new.get('default')!r}", f"put it back, or {NEW_MAJOR}: add_input writes the old default")
        elif can_be_left_out(old) and not can_be_left_out(new):
            yield broken("it must be given now", "keep it optional or give it the default it had in effect")
    for choice in old.get("choices", []):
        if new.get("choices") and choice not in new["choices"] and choice not in new.get("choice_aliases", {}):
            yield broken(f"the choice {choice!r} is gone", f"name the choice that replaces it: choices_were={{{choice!r}: ...}}; without one, {NEW_MAJOR} (map_value)")
    for choice in old.get("choice_aliases", {}):
        if new.get("choices") and choice not in new["choices"] and choice not in new.get("choice_aliases", {}):
            yield broken(f"the former choice {choice!r} is no longer understood", "keep it in choices_were: an alpha may have saved it")
    if new.get("choices") and not old.get("choices"):
        yield broken("only listed choices are taken now")
    for what in bounds(old, new):
        yield broken(what)
    if new.get("regex") not in (None, old.get("regex")):
        yield broken("the pattern its text must match changed")
    if new.get("extensions") and set(old.get("extensions") or ["any file"]) - set(new["extensions"]):
        yield broken(f"files it took are refused now: {sorted(set(old.get('extensions') or ['any file']) - set(new['extensions']))}", "keep the extensions and add to them")
    if extra := set(new.get("requires", [])) - set(old.get("requires", [])):
        yield broken(f"what is connected must now have {sorted(extra)}")
    for flag, lost in (("link_only", "a typed value is no longer taken"), ("const_only", "a connection is no longer taken")):
        if new.get(flag) and not old.get(flag):
            yield broken(lost)
    if old.get("variadic") != new.get("variadic"):
        (low, high), now = old.get("variadic") or (1, 1), new.get("variadic")
        if not now or not old.get("variadic") or now[0] > low or (now[1] is not None and (high is None or now[1] < high)):
            yield broken(f"how many items it takes changed from {old.get('variadic')} to {now}")
    for arch, value in old.get("arch_defaults", {}).items():
        if new.get("arch_defaults", {}).get(arch) != value:
            yield broken(f"what auto means for {arch} changed from {value!r} to {new.get('arch_defaults', {}).get(arch)!r}", "keep the value of every model that has one")


def compare_node(where: str, old: Json, new: Json, called: str) -> Iterator[Break]:
    """Two specs of one major version, or an old one after its migrations against the newer major. `called`: its id now."""

    def broken(at: str, what: str, how: str) -> Break:
        return Break(f"{where} {at}".strip(), what, WORKFLOWS, how)

    if bool(old.get("output_node")) != bool(new.get("output_node")):
        yield broken("", "it is an output node now" if new.get("output_node") else "it is no output node any more: a run skips it", f"put output_node back, or {NEW_MAJOR}")
    matched = set()
    for name, port in old.get("inputs", {}).items():
        now = named(new.get("inputs", {}), name)
        if now is None:
            yield broken(f"input {name}", "it is gone", f"give the input that replaces it its old name: was=[{name!r}]; without one, {NEW_MAJOR} (remove_input)")
            continue
        matched.add(now)
        yield from compare_input(f"{where} input {name}", port, new["inputs"][now])
        for alias in port.get("aliases", []):
            if named(new["inputs"], alias) != now:
                yield broken(f"input {name}", f"its former name {alias!r} is no longer understood", "keep every name in was: an alpha may have saved it")
    for name in new.get("inputs", {}).keys() - matched:
        if not can_be_left_out(new["inputs"][name]):
            yield broken(f"input {name}", "a new input that must be given", "give it a default (what the node did before it had the input) or make it optional")
    for name, port in old.get("outputs", {}).items():
        now = named(new.get("outputs", {}), name)
        if now is None:
            yield broken(f"output {name}", "it is gone", f"give the output that replaces it its old name: was=[{name!r}]")
            continue
        if not wider_port_type(new["outputs"][now]["type"], port["type"], constants=False):
            yield broken(f"output {name}", f"the type changed from {port['type']} to {new['outputs'][now]['type']}", "keep it and add a new output (or a new node) with the other type")
        for alias in port.get("aliases", []):
            if named(new["outputs"], alias) != now:
                yield broken(f"output {name}", f"its former name {alias!r} is no longer understood", "keep every name in was: an alpha may have saved it")
    for var, rule in old.get("type_params", {}).items():
        now = new.get("type_params", {}).get(var, rule)
        low, high = rule.get("one_of", []), now.get("one_of", [])
        narrowed = high and (not low or set(low) - set(high))
        if narrowed or (now.get("bound") and not within(rule.get("bound") or "", now["bound"])) or rule.get("bind") != now.get("bind"):
            yield broken(f"type {var}", f"what it may be changed from {rule} to {now}", "only widen it, or add a new node")
    always = {name for name, port in old.get("inputs", {}).items() if not can_be_left_out(port)}
    for group in new.get("require_any", []):
        if not always & set(group) and not any(set(g) <= set(group) for g in old.get("require_any", [])):
            yield broken("", f"one of {group} must be given now", "let the node work without them, as before")
    if old.get("ports_from") != new.get("ports_from"):
        yield broken("", f"the subgraphs its ports come from changed from {old.get('ports_from')} to {new.get('ports_from')}", "add a new node")
    for name in old.get("aliases", []):
        if name not in new.get("aliases", []) and name != called:
            yield broken("", f"its former id {name!r} is no longer understood", "keep every id in was: an alpha may have saved it")
    for step in old.get("migrations", []):
        if step not in new.get("migrations", []):
            yield broken("", f"the migration from version {step['from']} is gone or changed", "keep it as it is: it brings workflows of the alphas up to date")


def migrated(old: Json, node: Json) -> tuple[Json, str | None]:
    """The frozen entry after the migrations of a newer major (as graft-graph's `upgrade_node` rewrites a document), and the type it
    ends as when a step retypes it."""
    old, target = copy.deepcopy(old), None
    old["migrations"] = []
    inputs = old.setdefault("inputs", {})
    first = int(old["version"].partition(".")[0])
    for step in sorted(node.get("migrations", []), key=lambda s: s["from"]):
        for op in step["ops"] if step["from"] >= first else []:
            match op["op"]:
                case "rename_input" if op["from"] in inputs:
                    inputs[op["to"]] = inputs.pop(op["from"])
                case "rename_output" if op["from"] in old.get("outputs", {}):
                    old["outputs"][op["to"]] = old["outputs"].pop(op["from"])
                case "remove_input":
                    inputs.pop(op["name"], None)
                case "add_input":
                    inputs.setdefault(op["name"], {"type": node.get("inputs", {}).get(op["name"], {}).get("type", "?")})["given"] = op["value"]
                case "map_value" if op["input"] in inputs:
                    port = inputs[op["input"]]
                    if "choices" in port:
                        port["choices"] = [c for c in (op["map"].get(c, c) for c in port["choices"]) if isinstance(c, str)]
                case "retype":
                    target = op["to"]
    return old, target


def compare_nodes(frozen: Json, now: Json) -> Iterator[Break]:
    """`{pack: {"Sampler@1": entry}}` of the snapshot and of the code."""
    for pack, nodes in frozen.items():
        if pack not in now:
            yield Break(pack, "the pack is gone", BOTH, "keep its id; a plugin name has no alias")
            continue
        for key, old in nodes.items():
            where, (name, _, major) = f"{pack}/{key}", key.partition("@")
            called = {k: n for k, n in now[pack].items() if k.partition("@")[0] == name} or {k: n for k, n in now[pack].items() if name in n.get("aliases", [])}
            same = next((k for k in called if k.partition("@")[2] == major), None)
            if same:
                new = called[same]
                yield from compare_node(where, old, new, same.partition("@")[0])
                if number(new["version"]) < number(old["version"]):
                    yield Break(where, f"the version went down from {old['version']} to {new['version']}", WORKFLOWS, "a workflow asks for at least the version it was saved with: only raise it")
                elif number(new["version"]) == number(old["version"]) and grew(old, new):
                    yield Break(where, f"it has more than {old['version']} had, under the same version", WORKFLOWS,
                                f"raise it to {major}.{number(new['version'])[1] + 1}: the version says which Graft can open it")
                continue
            newer = min((k for k in called if int(k.partition("@")[2]) > int(major)), key=lambda k: int(k.partition("@")[2]), default=None)
            if not newer:
                yield Break(where, "the node is gone", WORKFLOWS, f"keep it and set deprecated, or give the node that replaces it its old id: was=[{name!r}]")
                continue
            new = called[newer]
            entry, target = migrated(old, new)
            if target:
                plugin, _, rest = target.partition("@")
                version, _, to = rest.partition("/")
                newer, entry["aliases"] = f"{to}@{version.split('.')[0]}", []
                new = now.get(plugin, {}).get(newer)
                if new is None:
                    yield Break(where, f"its migration makes it {target}, which does not exist", WORKFLOWS, "name a node that is installed")
                    continue
            for b in compare_node(where, entry, new, newer.partition("@")[0]):
                yield Break(b.where, f"after its migration to {new['version']}: {b.what}", b.who, f"let the migration cover it; {b.how}")


def number(version: str) -> tuple[int, ...]:
    return tuple(int(p) for p in version.split("."))


def grew(old: Json, new: Json) -> bool:
    """An input, output, choice or alias that the frozen entry does not have."""

    def names(node: Json) -> set[tuple[str, ...]]:
        found = {("alias", a) for a in node.get("aliases", [])}
        for side in ("inputs", "outputs"):
            for name, port in node.get(side, {}).items():
                found |= {(side, name)} | {(side, name, kind, x) for kind in ("aliases", "choices", "choice_aliases") for x in port.get(kind, [])}
        return found

    return bool(names(new) - names(old))


# --- what packs declare, and the categories ---------------------------------------------------------------------------------


def compare_packs(frozen: Json, now: Json) -> Iterator[Break]:
    for what, title in (("archs", "architecture"), ("model_kinds", "model kind"), ("types", "type")):
        have = {name for pack in now.values() for name in pack.get(what, [])}
        for pack, entry in frozen.items():
            for name in entry.get(what, []):
                if name not in have:
                    yield Break(f"{pack} {title} {name}", "it is gone", BOTH, "keep the name: it has no alias. A better one can be added beside it")


def compare_categories(frozen: Json, now: Json) -> Iterator[Break]:
    for path in frozen:
        if path not in now:
            yield Break(f"category {path}", "it is gone", "plugins that put their nodes there: they fall out of the tree", "keep the path; its label may change")


# --- the Python API ---------------------------------------------------------------------------------------------------------

# A parameter that took the left one may take the right ones instead.
WIDER = {"list": {"Sequence", "Iterable", "Collection"}, "tuple": {"Sequence", "Iterable", "Collection"}, "dict": {"Mapping", "Iterable"},
         "Sequence": {"Iterable", "Collection"}, "Mapping": {"Iterable"}, "int": {"float"}, "Iterator": {"Iterable"}}


def plain(annotation: str) -> str:
    """Without module names: `torch.Tensor | None` and `Tensor | None` are one type."""
    text = re.sub(r"\b(?:[A-Za-z_]\w*\.)+(?=[A-Za-z_])", "", annotation.strip())
    return re.sub(r"^Optional\[(.*)\]$", r"\1 | None", text)


def wider(old: str, new: str) -> bool:
    """Every value of the annotation `old` is one of `new`; no annotation means anything."""
    if old == new or not new:
        return True
    old, new = plain(old), plain(new)
    if old == new or new in ("Any", "object"):
        return True
    options = top_level(new, "|")
    return bool(old) and all(any(one_wider(o, n) for n in options) for o in top_level(old, "|"))


def one_wider(old: str, new: str) -> bool:
    if old == new or new in ("Any", "object"):
        return True
    (a, _, inner_a), (b, _, inner_b) = old.partition("["), new.partition("[")
    if a == b == "Literal":
        return set(top_level(inner_a[:-1], ",")) <= set(top_level(inner_b[:-1], ","))
    return b in WIDER.get(a, ()) and (not inner_b or inner_a == inner_b)


@dataclass
class Param:
    name: str
    place: int | None  # None: by keyword only
    type: str
    default: str | None


def parameters(params: Json) -> dict[str, Param]:
    out: dict[str, Param] = {}
    place: int | None = 0
    for name, text in params.items():
        head, *default = text.split("= ", 1)
        if name.startswith("**"):
            out["**"] = Param(name, None, head.strip(), "")
        elif name.startswith("*"):
            place = None
            if name != "*":
                out["*args"] = Param(name, None, head.strip(), "")
        elif name != "/":
            out[name] = Param(name, place, head.strip(), default[0] if default else None)
            place = None if place is None else place + 1
    return out


def compare_call(where: str, old: Json, new: Json) -> Iterator[Break]:
    def broken(what: str, how: str) -> Break:
        return Break(where, what, PLUGINS, how)

    was, now = parameters(old), parameters(new)
    for key, p in was.items():
        if key not in now:
            yield broken(f"the argument {p.name} is gone", "keep taking it (it may do nothing and log graft.deprecated); an argument has no alias")
            continue
        q = now[key]
        if p.place is not None and q.place != p.place:
            how = "it is taken by keyword only now" if q.place is None else f"it moved from place {p.place + 1} to {q.place + 1}"
            yield broken(f"the argument {p.name}: {how}", "leave the arguments where they are; add new ones after them, best behind a *")
        if not wider(p.type, q.type):
            yield broken(f"the argument {p.name}: the type changed from {p.type or 'any'} to {q.type}", "take what it took and the new type as well")
        if p.default is not None and q.default is None:
            yield broken(f"the argument {p.name} must be given now", "keep its default")
        elif p.default is not None and p.default != q.default:
            yield broken(f"the argument {p.name}: the default changed from {p.default} to {q.default}", "keep the default; add a new argument or function for the other behaviour")
    for key in now.keys() - was.keys():
        if now[key].default is None:
            yield broken(f"the new argument {now[key].name} must be given", "give it a default that does what the function did before")


def compare_member(where: str, old: Json, new: Json) -> Iterator[Break]:
    def broken(what: str, how: str) -> Break:
        return Break(where, what, PLUGINS, how)

    kind = next(k for k in ("def", "class", "value", "type") if k in old)
    if kind not in new:
        yield broken(f"it was a {kind} and is something else now", "keep the name for what it is; add a new name")
        return
    if kind == "def":
        yield from compare_call(where, old["def"], new["def"])
        if old.get("bound") != new.get("bound"):
            yield broken(f"it is called differently: {old.get('bound', 'on an object')} before, {new.get('bound', 'on an object')} now", "keep how it is called")
        if not wider(new.get("returns", ""), old.get("returns", "")):
            yield broken(f"what it returns changed from {old['returns']} to {new.get('returns') or 'anything'}", "return what it returned; add a new function for the other")
    elif kind == "class":
        for base in old["class"]:
            if base not in new["class"]:
                yield broken(f"it is no {base} any more", f"keep the base class: code that expects or catches {base} gets it")
        if "new" in old:
            yield from compare_call(where, old["new"], new.get("new", {}))
        if old.get("dataclass"):  # plugins read the fields as well as give them
            was, now = parameters(old["new"]), parameters(new.get("new", {}))
            for name in was.keys() & now.keys():
                if not wider(now[name].type, was[name].type):
                    yield Break(f"{where}.{name}", f"its type changed from {was[name].type} to {now[name].type}", PLUGINS, "keep the type: plugins read the field; add a new one")
        for name, member in old.get("members", {}).items():
            if name not in new.get("members", {}):
                yield Break(f"{where}.{name}", "it is gone", PLUGINS, "keep it (graft.deprecated says once what to use instead)")
            else:
                yield from compare_member(f"{where}.{name}", member, new["members"][name])
    elif kind == "type" and not wider(new["type"], old["type"]):
        yield broken(f"its type changed from {old['type']} to {new['type']}", "keep the type; add a new name for the other")
    elif kind == "value" and not keeps(old["value"], new["value"]):
        yield broken(f"its value changed from {old['value']!r} to {new['value']!r}", "only add to it; a new name for another value")


def keeps(old: Any, new: Any) -> bool:
    """A constant that is the same, or has everything it had."""
    if isinstance(old, dict) and isinstance(new, dict):
        return all(k in new and new[k] == v for k, v in old.items())
    if isinstance(old, list) and isinstance(new, list):
        return all(v in new for v in old)
    return old == new


def compare_api(frozen: Json, now: Json) -> Iterator[Break]:
    public = {name: shape for names in now.values() for name, shape in names.items()}
    for module, names in frozen.items():
        for name, old in names.items():
            where = f"{module}.{name}"
            new = now.get(module, {}).get(name)
            if new is None and module == REACHED:  # it may have become a public name since
                new = public.get(name)
            if new is None:
                yield Break(where, "it is gone", PLUGINS, "keep the name, calling what replaces it, with graft.deprecated(old, new)")
            else:
                yield from compare_member(where, old, new)


# --- formats, MCP tools, command line ---------------------------------------------------------------------------------------


def compare_fields(where: str, old: Json, new: Json, who: str, gone: str) -> Iterator[Break]:
    """The fields of an object that somebody else writes: a file, or the arguments of a tool."""

    def broken(at: str, what: str, how: str) -> Break:
        return Break(f"{where} {at}", what, who, how)

    for name, field in old.items():
        if name not in new:
            yield broken(name, "it is gone", gone)
            continue
        now = new[name]
        options = top_level(now["type"], "|")
        if "any" not in options and not all(t in options or (t == "integer" and "number" in options) for t in top_level(field["type"], "|")):
            yield broken(name, f"the type changed from {field['type']} to {now['type']}", "take what it took and the new form as well")
        if now.get("required") and not field.get("required"):
            yield broken(name, "it must be given now", "keep it optional")
        if field.get("default") != now.get("default"):
            yield broken(name, f"what leaving it out means changed from {field.get('default')!r} to {now.get('default')!r}", "keep the default")
        for what in bounds(field, now):
            yield broken(name, what, "keep taking every value it took")
    for name in new.keys() - old.keys():
        if new[name].get("required"):
            yield broken(name, "a new one that must be given", "make it optional, with what happened before as the default")


def compare_formats(frozen: Json, now: Json) -> Iterator[Break]:
    for name, version in frozen.get("versions", {}).items():
        if now.get("versions", {}).get(name) != version:
            yield Break(f"{name} version", f"it changed from {version} to {now.get('versions', {}).get(name)}", READERS, f"stay at {version}: new fields are optional and need no new version")
    keep = "keep reading and writing it under this name (#[serde(rename)] when the Rust name changes); something better gets a new name beside it"
    for name, old in frozen.get("types", {}).items():
        where, new = f"format {name}", now.get("types", {}).get(name)
        if new is None:
            yield Break(where, "it is gone", READERS, "keep reading it; when only the Rust type has another name, #[schemars(rename)] keeps this one")
            continue
        for value in old.get("values", []):
            if value not in new.get("values", []):
                yield Break(where, f"the value {value!r} is gone", READERS, keep)
        if "type" in old and not set(top_level(old["type"], "|")) <= set(top_level(new.get("type", ""), "|")):
            yield Break(where, f"it changed from {old['type']} to {new.get('type')}", READERS, "read the old form as well")
        if "fields" in old:
            yield from compare_fields(where, old["fields"], new.get("fields", {}), READERS, keep)
        for variant, fields in old.get("variants", {}).items():
            if variant not in new.get("variants", {}):
                yield Break(f"{where} {variant}", "it is gone", READERS, keep)
            else:
                yield from compare_fields(f"{where} {variant}", fields, new["variants"][variant], READERS, keep)


def compare_tools(frozen: Json, now: Json) -> Iterator[Break]:
    for tool, old in frozen.items():
        if tool not in now:
            yield Break(f"MCP tool {tool}", "it is gone", AGENTS, "keep the name, answering as before; a better tool gets a new name")
        else:
            yield from compare_fields(f"MCP tool {tool} argument", old, now[tool], AGENTS, "keep taking it")


def compare_commands(frozen: Json, now: Json) -> Iterator[Break]:
    def find(path: str) -> Json | None:
        if path in now:
            return now[path]
        parent, _, last = path.rpartition(" ")
        return next((c for p, c in now.items() if p.rpartition(" ")[0] == parent and last in c.get("aliases", [])), None)

    def spellings(name: str, arg: Json) -> set[str]:
        return {name, arg.get("short", name), *arg.get("aliases", [])}

    for path, old in frozen.items():
        new = find(path)
        if new is None:
            yield Break(path, "the command is gone", SCRIPTS, "keep it, or name it as an alias of the one that replaces it: #[command(alias = ...)]")
            continue
        matched = set()
        for name, arg in old["args"].items():
            def broken(what: str, how: str, at: str = f"{path} {name}") -> Break:
                return Break(at, what, SCRIPTS, how)

            if "place" in arg:
                found = {k: a for k, a in new["args"].items() if a.get("place") == arg["place"]}
                if name in new["args"] and name not in found:
                    yield broken("it moved to another place", "leave the arguments where they are and add an option")
            else:
                found = {k: a for k, a in new["args"].items() if spellings(name, arg) & spellings(k, a)}
            if not found:
                yield broken("it is gone", "keep taking it (it may do nothing and say so), or name it as an alias: #[arg(alias = ...)]")
                continue
            key, now_arg = next(iter(found.items()))
            matched.add(key)
            if "place" not in arg and (lost := spellings(name, arg) - spellings(key, now_arg)):
                yield broken(f"{', '.join(sorted(lost))} is no longer understood", "keep every spelling: #[arg(alias = ...)]")
            if arg["value"] != now_arg["value"]:
                yield broken("it takes a value now" if now_arg["value"] else "it takes no value any more", "add a new option")
            if arg.get("many") and not now_arg.get("many"):
                yield broken("it can be given only once now", "keep taking several")
            if now_arg.get("required") and not arg.get("required"):
                yield broken("it must be given now", "keep it optional")
            if arg.get("default") != now_arg.get("default"):
                yield broken(f"the default changed from {arg.get('default')} to {now_arg.get('default')}", "keep the default")
            if now_arg.get("choices") and (lost := set(arg.get("choices") or ["any text"]) - set(now_arg["choices"])):
                yield broken(f"no longer taken: {', '.join(sorted(lost))}", "keep every value it took")
        for name in new["args"].keys() - matched:
            if new["args"][name].get("required"):
                yield Break(f"{path} {name}", "a new argument that must be given", SCRIPTS, "make it optional")


RULES: dict[str, Callable[[Json, Json], Iterator[Break]]] = {
    "sdk": compare_api,
    "nodes": compare_nodes,
    "packs": compare_packs,
    "categories": compare_categories,
    "formats": compare_formats,
    "mcp": compare_tools,
    "commands": compare_commands,
}


# --- what is new ------------------------------------------------------------------------------------------------------------


# One value each, not a collection that grows entry by entry.
WHOLE = {"def", "new", "default", "variadic", "requires", "require_any", "ports_from", "migrations"}


def added(old: Any, new: Any, at: str = "") -> Iterator[str]:
    """Paths of what the snapshot does not have yet."""
    if at.rpartition(" ")[2] in WHOLE:
        yield from [] if old == new else [f"{at}: {old} is now {new}"]
    elif isinstance(old, dict) and isinstance(new, dict):
        for key, value in new.items():
            yield from added(old[key], value, f"{at} {key}") if key in old else [f"{at} {key}".strip()]
    elif isinstance(old, list) and isinstance(new, list):
        yield from (f"{at} {item}".strip() for item in new if item not in old)
    elif old != new:
        yield f"{at}: {old} is now {new}"


def merged(old: Any, new: Any) -> Any:
    """The snapshot with what was added: every key and item stays, in its place; a value that only became wider is taken over."""
    if isinstance(old, dict) and isinstance(new, dict):
        out, before = list(old), None
        for key in new:
            if key not in old:
                out.insert(out.index(before) + 1 if before in out else 0, key)
            before = key
        both = {key: new[key] if key in WHOLE else merged(old[key], new[key]) for key in old.keys() & new.keys()}
        return {key: both.get(key, old.get(key, new.get(key))) for key in out}
    if isinstance(old, list) and isinstance(new, list):
        return [*old, *(item for item in new if item not in old)]
    return new
