"""What `graft check` says about the written form of a plugin's declarations: types, versions, defaults, and the keys and fields of
`[tool.graft]`. The app turns off a node or a plugin that has some of this wrong and reads past the rest; only the check refuses it.
A plugin that is installed is never judged by this module: the worker does not import it."""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable, Iterator
from typing import Any

from graft.opaque_registry import KIND_PATTERN

VALUE_TYPES = frozenset({"Int", "Float", "String", "Bool", "Seed", "Image", "Mask", "Audio", "Video"})
ARCH_TYPES = frozenset({"Model", "Clip", "Vae", "Conditioning", "Latent"})
HOLDERS = ARCH_TYPES | {"List", "Opaque", "File", "ModelFile", "ModelDir"}
# Every longer word is a type of Graft, of now or of a later 0.1.x, so a plugin's variable never changes its meaning.
TYPE_VAR = re.compile(r"[A-Z][0-9]*")
SECRET = "graft.secret"

_DOTTED = re.compile(r"[a-z][a-z0-9_]*(\.[a-z0-9_]+)*")
_MIME = re.compile(r"[\w.+*-]+/[\w.+*-]+")
_NODE_VERSION = re.compile(r"\d{1,5}\.\d{1,5}")
_NUMBER = r"(?:0|[1-9]\d*)"
_TAGS = r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?"
_VERSION = re.compile(rf"{_NUMBER}\.{_NUMBER}\.{_NUMBER}{_TAGS}")
_RANGE = re.compile(rf"\*|(?:=|>=|<=|>|<|~|\^)?\s*{_NUMBER}(?:\.(?:{_NUMBER}|[*xX]))?(?:\.(?:{_NUMBER}|[*xX]))?{_TAGS}")

TOOL_KEYS = frozenset({"name", "title", "license", "sdk", "requires", "modules", "environment", "archs", "opaque_types", "subgraph_nodes",
                       "unprefixed", "category_labels", "model_rules", "models", "cards"})
ENVIRONMENT_KEYS = frozenset({"group", "python", "torch_indexes", "on_demand"})
# environment.on_demand (0.1.4): the package its question names, the package's licence and what it is.
ON_DEMAND_KEYS = ("package", "license", "why")
# The fields of an entry: those it must have, and the others.
ENTRIES = {
    "archs": ("id", "title"), "opaque_types": ("kind", "title"), "subgraph_nodes": ("id", "version", "file"),
}
OTHER_FIELDS = {
    "archs": {"parent", "latent", "text_encoder", "vae", "sampling"}, "opaque_types": {"description", "handle"}, "subgraph_nodes": {"aliases", "was", "migrations"},
}
LATENT_FIELDS = frozenset({"channels", "downscale", "size_step", "max_pixels", "kind", "temporal", "frames_rule", "audio_rate", "sample_rate", "parts"})
SAMPLING_VALUES = ("steps", "cfg", "sampler", "scheduler")
SAMPLING_FIELDS = frozenset({*SAMPLING_VALUES, "variants"})
VARIANT_FIELDS = frozenset({*SAMPLING_VALUES, "name", "words", "pattern"})


# --- types -------------------------------------------------------------------------------------------------------------------


def type_problem(ty: str) -> str | None:
    """What is wrong with a port type as it is written, as the app reads it; None when nothing is."""
    text = ty.strip()
    if text.count("<") != text.count(">"):
        return f"has an unbalanced type {ty!r}"
    head, opened, inner = text.partition("<")
    if not opened:
        if head in HOLDERS:
            return f"has the type {ty!r}, which needs to say of what: {head}<...>"
        return None if head in VALUE_TYPES or TYPE_VAR.fullmatch(head) else _unknown(ty, head)
    if not inner.endswith(">") or head not in HOLDERS:
        return f"has the type {ty!r}, which is none of Graft's"
    inner = inner[:-1].strip()
    if head == "List":
        return type_problem(inner)
    if '"' in inner or "'" in inner:
        bare = inner.replace('"', "").replace("'", "")
        return f"has the type {ty!r}: write {head}<{bare}>, without quotes (they would be part of the name, and nothing else has that name)"
    if head in ARCH_TYPES:
        name, bounded, bound = (part.strip() for part in inner.partition(":"))
        if name[:1].isupper():
            return _unknown(ty, name) if not TYPE_VAR.fullmatch(name) else _not_a_name(ty, bound) if bounded else None
        return _not_a_name(ty, inner)
    if head == "File":
        return None if _MIME.fullmatch(inner) else f"has the type {ty!r}, but {inner!r} is no MIME type (image/png, image/*)"
    if head == "Opaque":
        return None if KIND_PATTERN.match(inner) else f"has the type {ty!r}, but {inner!r} is no opaque kind (dotted lower case, as in acme_hello.thing)"
    return _not_a_name(ty, inner)


def _not_a_name(ty: str, name: str) -> str | None:
    return None if _DOTTED.fullmatch(name) else f"has the type {ty!r}, but {name!r} is no name (lower case, digits and _, parts joined by dots)"


def _unknown(ty: str, word: str) -> str:
    return (f"has the type {ty!r}, and {word!r} is no type Graft knows. A type variable is one capital letter, with digits when you need "
            "more (A, T2): longer words are Graft's own, now or in a later 0.1.x")


def is_secret(ty: str) -> bool:
    return f"<{SECRET}>" in "".join(ty.split())


# --- defaults ----------------------------------------------------------------------------------------------------------------


def _of_type(ty: str, value: Any) -> bool:
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if ty == "Int":
        return number and float(value).is_integer()
    if ty == "Float":
        return number
    if ty == "Seed":
        return isinstance(value, dict) and value.get("mode") in ("fixed", "random", "increment") or number
    kind = {"String": str, "Bool": bool}.get(ty)
    return kind is None or isinstance(value, kind)


def value_problem(port: dict[str, Any], value: Any) -> str | None:
    """Why the app would not take `value` for this input, or None."""
    ty, limits = port["ty"].strip(), port.get("constraints") or {}
    if ty.startswith("List<") and isinstance(value, list):
        item = {**port, "ty": ty[len("List<"):-1]}
        return next((why for v in value if (why := value_problem(item, v))), None)
    if not _of_type(ty, value):
        return f"{value!r} is no {ty}"
    if (choices := limits.get("choices")) and value not in choices:
        return f"{value!r} is none of its choices ({', '.join(map(str, choices[:6]))}{', ...' if len(choices) > 6 else ''})"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if (low := limits.get("min")) is not None and value < low:
            return f"{value!r} is below its min, {low}"
        if (high := limits.get("max")) is not None and value > high:
            return f"{value!r} is above its max, {high}"
    return None


# --- nodes -------------------------------------------------------------------------------------------------------------------


def node_problems(node: dict[str, Any]) -> Iterator[str]:
    nid = node["id"]
    if not _NODE_VERSION.fullmatch(str(node.get("version", "1.0"))):
        yield f"{nid}: version {node['version']!r} is not major.minor (\"1.0\"), so the app disables the node"
    for param in node.get("type_params", []):
        if not TYPE_VAR.fullmatch(param["name"]):
            yield (f"{nid}: type_params has {param['name']!r}. A type variable is one capital letter, with digits when you need more (A, T2): "
                   "longer words are Graft's own, now or in a later 0.1.x")
    for port in [*node["inputs"], *node["outputs"]]:
        if why := type_problem(port["ty"]):
            yield f"{nid}: port {port['name']!r} {why}"
    for port in node["inputs"]:
        values = [("default", port["default"])] if port.get("default") is not None else []
        if port["ty"].strip() in ("Int", "Float"):  # a String with the choice "auto" may name numbers for its models
            values += [(f"arch_defaults[{arch!r}]", v) for arch, v in (port.get("arch_defaults") or {}).items()]
        for what, value in values:
            if why := value_problem(port, value):
                yield f"{nid}.{port['name']}: its {what} {why}"


def secret_problems(manifest: dict[str, Any]) -> Iterator[str]:
    """The Secret type is Graft's own: a node would get the variable's name, not its value."""
    for node in manifest["nodes"]:
        for port in [*node["inputs"], *node["outputs"]]:
            if is_secret(port["ty"]):
                yield (f"{node['id']}.{port['name']}: the type Opaque<{SECRET}> is reserved, because Graft does not hand a secret to a plugin yet (the node "
                       "would get its name). Do not take a key as a String either: it would be saved in the workflow and in its pictures")


def case_warnings(manifest: dict[str, Any]) -> Iterator[str]:
    for node in manifest["nodes"]:
        if not re.fullmatch(r"[A-Z][A-Za-z0-9]*", node["id"]):
            yield f"node id {node['id']!r} is not in PascalCase (LoadDepthModel), as every other node's is; with was=[{node['id']!r}] old workflows follow a new id"
        for what, ports in (("input", node["inputs"]), ("output", node["outputs"])):
            for port in ports:
                if not re.fullmatch(r"[a-z][a-z0-9_]*", port["name"]):
                    yield f"{node['id']}: {what} {port['name']!r} is not in snake_case (image_1, start_percent); with was=[{port['name']!r}] old workflows follow a new name"


# --- [tool.graft] ------------------------------------------------------------------------------------------------------------


def _unknown_keys(where: str, keys: Iterable[str], known: Iterable[str]) -> Iterator[str]:
    for key in keys:
        if key not in known:
            near = difflib.get_close_matches(key, known, 1)
            yield f"{where} has the key {key!r}, which Graft does not know" + (f": did you mean {near[0]!r}?" if near else f" (it knows {', '.join(sorted(known))})")


def _on_demand_problems(on_demand: Any) -> Iterator[str]:
    """An environment built on demand names the package its question is about, its licence and what it is, in words."""
    where = "[tool.graft].environment.on_demand"
    if not isinstance(on_demand, dict):
        yield f"{where} is a table, as in on_demand = {{ package = \"bpy\", license = \"GPL-3.0\", why = \"Blender as a Python module\" }}"
        return
    yield from _unknown_keys(where, on_demand, ON_DEMAND_KEYS)
    for key in ON_DEMAND_KEYS:
        if not isinstance(on_demand.get(key), str) or not on_demand[key].strip():
            yield f"{where} has no {key}, which its question names"


def malformed_entries(tool: dict[str, Any]) -> list[str]:
    """Lists in `[tool.graft]` whose entries are no tables; nothing else can be read then."""
    return [f"[tool.graft].{key} is a list of tables, as in {key} = [{{ {', '.join(f'{f} = ...' for f in needed)} }}]"
            for key, needed in ENTRIES.items()
            if not isinstance(tool.get(key, []), list) or not all(isinstance(e, dict) for e in tool.get(key, []))]


def table_problems(project: dict[str, Any], tool: dict[str, Any]) -> Iterator[str]:
    """`[project]` and `[tool.graft]` as the author wrote them."""
    if not _VERSION.fullmatch(str(project["version"])):
        yield f"[project].version {project['version']!r} is not major.minor.patch (\"1.0.0\"), so the app cannot read the manifest"
    yield from _unknown_keys("[tool.graft]", tool, TOOL_KEYS)
    yield from _unknown_keys("[tool.graft].environment", tool.get("environment", {}), ENVIRONMENT_KEYS)
    if (on_demand := tool.get("environment", {}).get("on_demand")) is not None:
        yield from _on_demand_problems(on_demand)
    ranges = {"sdk": tool.get("sdk", "*"), **{f"requires[{name!r}]": r for name, r in tool.get("requires", {}).items()}}
    for what, text in ranges.items():
        if not isinstance(text, str) or not all(_RANGE.fullmatch(part.strip()) for part in text.split(",")):
            yield f"[tool.graft].{what} {text!r} is no version range (\"^0.1\", \">=0.1.2, <0.2\")"


def entry_problems(manifest: dict[str, Any]) -> Iterator[str]:
    """Architectures, opaque types and subgraph nodes: the fields the app needs, and none it does not know."""
    for table, needed in ENTRIES.items():
        for entry in manifest[table]:
            where = f"{table} entry {entry.get('id') or entry.get('kind') or entry!r}"
            for field in needed:
                if not isinstance(entry.get(field), str) or not entry[field].strip():
                    yield f"{where} has no {field}, so the app leaves it out"
            yield from _unknown_keys(where, entry, {*needed, *OTHER_FIELDS[table]})
            if table == "subgraph_nodes" and not _NODE_VERSION.fullmatch(str(entry.get("version"))):
                yield f"{where}: version {entry.get('version')!r} is not major.minor (\"1.0\")"
            if table == "archs" and entry.get("latent") is not None:
                yield from _latent_problems(where, entry["latent"])
            if table == "archs" and entry.get("sampling") is not None:
                yield from _sampling_problems(where, entry["sampling"])


def _sampling_problems(where: str, sampling: Any) -> Iterator[str]:
    """The Sampler settings of an architecture (`ArchSpec.sampling`): four values, and variants with a name and how a file shows it."""
    if not isinstance(sampling, dict):
        yield f"{where}: sampling is a table, as in sampling = {{ steps = 28, cfg = 6.0, sampler = \"euler\", scheduler = \"normal\" }}"
        return
    yield from _unknown_keys(f"{where}: its sampling", sampling, SAMPLING_FIELDS)
    yield from _sampling_values(f"{where}: its sampling", sampling)
    variants = sampling.get("variants", [])
    if not isinstance(variants, list):
        yield f"{where}: its sampling variants are a list"
        return
    for v in variants:
        if not isinstance(v, dict) or not isinstance(v.get("name"), str) or not v["name"]:
            yield f"{where}: a sampling variant has no name"
            continue
        at = f"{where}: sampling variant {v['name']!r}"
        yield from _unknown_keys(at, v, VARIANT_FIELDS)
        yield from _sampling_values(at, v)
        words = v.get("words", [])
        if not isinstance(words, list) or not all(isinstance(w, str) and w.strip() for w in words):
            yield f"{at}: words are a list of texts"
        if "pattern" in v:
            try:
                re.compile(str(v["pattern"]))
            except re.error as e:
                yield f"{at}: pattern {v['pattern']!r} is no regular expression ({e})"


def _sampling_values(where: str, block: dict[str, Any]) -> Iterator[str]:
    if not isinstance(block.get("steps"), int) or isinstance(block.get("steps"), bool) or block["steps"] < 1:
        yield f"{where} has no steps (a whole number from 1)"
    if not isinstance(block.get("cfg"), (int, float)) or isinstance(block.get("cfg"), bool):
        yield f"{where} has no cfg (a number)"
    for field in ("sampler", "scheduler"):
        if not isinstance(block.get(field), str) or not block[field]:
            yield f"{where} has no {field}"


def _latent_problems(where: str, latent: Any) -> Iterator[str]:
    if not isinstance(latent, dict):
        yield f"{where}: latent is a table, as in latent = {{ channels = 16, downscale = 8 }}"
        return
    for field in ("channels", "downscale"):
        if not isinstance(latent.get(field), int):
            yield f"{where}: its latent has no {field}, so the app leaves the architecture out"
    yield from _unknown_keys(f"{where}: its latent", latent, LATENT_FIELDS)
    for name, part in (latent.get("parts") or {}).items():
        yield from _latent_problems(f"{where} part {name!r}", part)
