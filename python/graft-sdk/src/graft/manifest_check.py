"""`python -m graft check <plugin dir>`: import the plugin and verify that declarations, the written
manifest and the plugin's opaque classes agree. No GPU, no torch."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import graft
from graft import declaration_check
from graft.categories import CATEGORIES
from graft.declaration_check import ARCH_TYPES, TYPE_VAR
from graft.loaders import loaders
from graft.manifest import MANIFEST_FILE, ManifestError, collect, import_failure, read_tool_table, same_bounds, with_lower_bounds
from graft.manifest import installed_manifests as _installed_manifests
from graft.memory import held_caches
from graft.opaque_registry import opaque_classes

OPAQUE_TY = re.compile(r"Opaque<([^<>]+)>")
ARCH_TY = re.compile(r"\b(?:Model|Clip|Vae|Latent|Conditioning|ControlNet)<([a-z][^<>]*)>")
# Sub-types the model registry detects from file contents (graft-registry models/detect_*.rs). A model input may ask for
# one in its widget `arch`, as an architecture: the open-slot matcher accepts both.
DETECTED_SUBTYPES = frozenset({
    "clip_l", "clip_g", "clip", "t5xxl", "t5", "sdxl_union", "flux_xlabs", "flux_diffusers",
    "vit_h", "vit_l", "vit_g", "vit_b", "depth_anything_v2",
    # annotators, by file name (hint.rs)
    "hed", "pidinet", "mlsd", "lineart", "lineart_coarse", "lineart_anime", "upernet", "dwpose_det", "dwpose_pose", "scrfd", "arcface",
    "bisenet", "yunet",
})
# Kinds the registry gives files by their folder (graft-registry models/hint.rs) that no pack declares.
FOLDER_KINDS = frozenset({"embedding", "vocoder", "audio_vae", "stem_separator", "restoration", "segmenter", "captioner"})
MODEL_FILE_TY = re.compile(r"Model(?:File|Dir)<([^<>]+)>")
MODEL_TY = re.compile(r"(?:List<)?(?:Model|Clip|Vae|ModelFile|ModelDir)<")
STALE = "graft-plugin.json is stale: run `python -m graft build-manifest <plugin dir>`"


class Report(NamedTuple):
    problems: list[str]
    warnings: list[str]


def _duplicates(names: list[str]) -> list[str]:
    return sorted({n for n in names if names.count(n) > 1})


def type_var(ty: str) -> str | None:
    """The type variable in a type: `A` in `List<Latent<A>>`."""
    head, _, inner = ty.strip().partition("<")
    inner = inner.removesuffix(">").strip()
    if head == "List":
        return type_var(inner)
    name = inner.partition(":")[0].strip() if head in ARCH_TYPES and inner else ty.strip()
    return name if TYPE_VAR.fullmatch(name) else None


def _unlisted_models(node: dict[str, Any], handles: set[str]) -> list[str]:
    """Model inputs of a GPU node that `models=` does not name: the app then plans the run without their size. `handles` are
    the opaque kinds whose value is a model handle."""
    resources = node.get("resources", {})
    if resources.get("device") != "gpu":
        return []
    return [f"{node['id']}.{p['name']} ({p['ty']}) is a model but models= does not name it, so its memory is not planned for; "
            "leave it out only when the node keeps it on the CPU"
            for p in node["inputs"] if (MODEL_TY.match(p["ty"]) or handles.intersection(OPAQUE_TY.findall(p["ty"])))
            and p["name"] not in resources.get("models", [])]


def _reference_problems(node: dict[str, Any], ins: set[str], outs: set[str]) -> list[str]:
    """Sockets and texts that `references`, `text_through` and `names_in` name and the node does not have."""
    refs = node.get("references", {})
    shape = refs.get("shape")
    sockets = [refs.get("input"), refs.get("asset"), refs.get("video_sound")] if shape in ("slots", "list", "link") else []
    if shape in ("slots", "link", "spoken"):
        sockets += [name for kind in ("picture", "video", "sound") for name in refs.get(kind, [])]
    sockets += [refs.get("more"), refs.get("said"), *refs.get("also", [])]
    if shape == "slots":
        sockets += refs.get("size", {}).get("take", [])
    out = [f"references names {name!r}, which is not an input" for name in sockets if name and name not in ins]
    out += [f"names_in names {name!r}, which is not an input" for name in node.get("names_in", []) if name not in ins]
    for text, output in node.get("text_through", {}).items():
        if text not in ins or output not in outs:
            out.append(f"text_through maps {text!r} to {output!r}, and they are not an input and an output")
    for kind in refs.get("words", {}):
        if kind not in ("picture", "video", "sound"):
            out.append(f"references has words for {kind!r}; the kinds are picture, video and sound")
    return out


def _check_node(node: dict[str, Any]) -> list[str]:
    nid = node["id"]
    out = []
    ins, outs = node["inputs"], node["outputs"]
    for what, ports in (("input", ins), ("output", outs)):
        for dup in _duplicates([p["name"] for p in ports]):
            out.append(f"{nid}: duplicate {what} port {dup!r}")
    names = {p["name"] for p in ins}
    for m in node.get("resources", {}).get("models", []):
        if m not in names:
            out.append(f"{nid}: resources.models names {m!r}, which is not an input")
    for p in outs:
        src = p.get("caps_from")
        if src and src not in names:
            out.append(f"{nid}: output {p['name']!r} takes capabilities from {src!r}, which is not an input")
        for port, values in p.get("when", {}).items():
            choices = next((i.get("constraints", {}).get("choices") for i in ins if i["name"] == port), None)
            if port not in names:
                out.append(f"{nid}: output {p['name']!r} depends on {port!r}, which is not an input")
            elif not choices:
                out.append(f"{nid}: output {p['name']!r} depends on {port!r}, which has no choices")
            elif unknown := [v for v in values if v not in choices]:
                out.append(f"{nid}: output {p['name']!r} depends on {port} being {unknown[0]!r}, which is not one of its choices")
            elif not values:
                out.append(f"{nid}: output {p['name']!r} depends on {port!r} and names no value, so the node never gives it")
    if (writes := node.get("writes")) is not None:
        if writes != "session":
            out.append(f"{nid}: writes is {writes!r}; the one word there is is 'session' (only the session's temporary files)")
        elif not node.get("output_node"):
            out.append(f"{nid}: writes is for an output node, and this is none")
    for group in node.get("require_any", []):
        for port in (p for p in group if p not in names):
            out.append(f"{nid}: require_any names {port!r}, which is not an input")
    out += [f"{nid}: {problem}" for problem in _reference_problems(node, names, {p["name"] for p in outs})]
    for p in ins:
        pattern = p.get("constraints", {}).get("regex")
        try:
            re.compile(pattern or "")
        except re.error as e:
            out.append(f"{nid}.{p['name']}: regex {pattern!r} is not a regular expression ({e})")
    listed = {t["name"] for t in node["type_params"]}
    for p in ins + outs:
        if (var := type_var(p["ty"])) and var not in listed:
            out.append(f"{nid}.{p['name']} ({p['ty']}): the type variable {var} is not in type_params, so the app disables the node")
    return out + list(declaration_check.node_problems(node))


def _check_aliases(where: str, what: str, entries: list[tuple[str, list[str]]]) -> list[str]:
    """Former names (`was`) of one kind of thing: none is in use, and none belongs to two."""
    out = []
    current = {name for name, _ in entries}
    owner: dict[str, str] = {}
    for name, former in entries:
        for old in former:
            if old in current:
                out.append(f"{where}{what} {name!r} was {old!r}, but {old!r} is the name of {'that' if old == name else 'another'} {what} now")
            elif old in owner:
                out.append(f"{where}{old!r} is a former name of two {what}s, {owner[old]!r} and {name!r}" if owner[old] != name
                           else f"{where}{what} {name!r} lists its former name {old!r} twice")
            owner.setdefault(old, name)
    return out


def _check_names(manifest: dict[str, Any], plugin_dir: Path) -> list[str]:
    """The rules for `was` and `choices_were`, over the nodes and the subgraph nodes with the ports of their graphs."""
    graphs = []
    for s in manifest["subgraph_nodes"]:
        file = plugin_dir / s["file"]
        interface = json.loads(file.read_text(encoding="utf-8")).get("interface", {}) if file.is_file() else {}
        graphs.append({"id": s["id"], "aliases": s.get("aliases", []), "inputs": interface.get("inputs", []), "outputs": interface.get("outputs", [])})
    nodes = [*manifest["nodes"], *graphs]
    out = _check_aliases("", "node", [(n["id"], n.get("aliases", [])) for n in nodes])
    for n in nodes:
        for what, ports in (("input", n["inputs"]), ("output", n["outputs"])):
            out += _check_aliases(f"{n['id']}: ", what, [(p["name"], p.get("aliases", [])) for p in ports])
        for p in n["inputs"]:
            constraints = p.get("constraints", {})
            choices = constraints.get("choices", [])
            for old, now in constraints.get("choice_aliases", {}).items():
                if old in choices:
                    out.append(f"{n['id']}.{p['name']}: {old!r} is a choice now, so it cannot be a former name of {now!r}")
                if now not in choices:
                    out.append(f"{n['id']}.{p['name']}: choices_were says {old!r} is now {now!r}, which is not one of its choices")
    return out


def _check_categories(manifest: dict[str, Any]) -> list[str]:
    """Paths outside the shared tree, and other labels for a path in it: the nodes then stand apart in Add Node."""
    used: dict[str, list[str]] = {}
    for n in manifest["nodes"]:
        used.setdefault(n["category"], []).append(n["id"])
    out = [f"category {c!r} ({', '.join(ids[:3])}{', ...' if len(ids) > 3 else ''}) is not in Graft's category tree (plugin-manifest.md 3.1), so Add Node "
           "shows it as a group of its own: use a path of the tree where one fits" for c, ids in sorted(used.items()) if c not in CATEGORIES]
    return out + [f"category {c!r} is labelled {label!r}, but every other plugin calls it {CATEGORIES[c]!r}"
                  for c, label in manifest.get("category_labels", {}).items() if CATEGORIES.get(c, label) != label]


def _check_entry(node: dict[str, Any]) -> list[str]:
    """The entry resolves to a callable that accepts `ctx` and every input as keywords."""
    nid = node["id"]
    module, _, attr = node["implementations"][0]["entry"].partition(":")
    try:
        fn = getattr(importlib.import_module(module), attr)
    except (ImportError, AttributeError) as e:
        return [f"{nid}: entry {module}:{attr} does not resolve ({e})"]
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return []
    missing = [p["name"] for p in node["inputs"] if p["name"] not in params]
    return [f"{nid}: entry {attr}() does not accept input {m!r}" for m in missing]


def _check_opaque(manifest: dict[str, Any]) -> Report:
    declared = {t["kind"] for t in manifest["opaque_types"]}
    handles = {t["kind"] for t in manifest["opaque_types"] if t.get("handle")}  # a model handle crosses as itself: no class
    registered = opaque_classes()
    prefix = manifest["name"] + "."
    problems, warnings = [], []
    for kind in sorted(k for k in registered if k.startswith(prefix) and k not in declared):
        problems.append(f"opaque class {kind!r} is registered but not listed in [tool.graft].opaque_types")
    for kind in sorted(handles & registered.keys()):
        problems.append(f"opaque type {kind!r} says handle = true, but a class is registered for it")
    for kind in sorted(declared - handles - registered.keys()):
        warnings.append(f"opaque type {kind!r} is declared but no class is registered yet")
    used = {k for n in manifest["nodes"] for p in n["inputs"] + n["outputs"] for k in OPAQUE_TY.findall(p["ty"])}
    for kind in sorted(k for k in used if k.startswith(prefix) and k not in declared):
        problems.append(f"nodes use Opaque<{kind}>, which is not listed in [tool.graft].opaque_types")
    return Report(problems, warnings)


def _declared(installed: list[dict[str, Any]]) -> tuple[set[str], set[str]] | None:
    """Arch ids and detection sub-types the installed packs declare; None when graft.core is not among them."""
    if not any(m.get("name") == "graft.core" for m in installed):
        return None
    archs = {a["id"] for m in installed for a in m.get("archs", [])}
    subtypes = {r["subtype"] for m in installed for r in m.get("model_rules", []) if r.get("subtype")}
    return archs, subtypes


def _check_archs(manifest: dict[str, Any]) -> Report:
    """Every architecture id the plugin names must be declared by a plugin: its own `[tool.graft] archs`, or graft.core.
    Detection sub-types may stand in for an architecture in a model input's `arch` filter."""
    own = {a["id"] for a in manifest["archs"]}
    declared = _declared(_installed_manifests())
    subtypes = DETECTED_SUBTYPES | {r["subtype"] for r in manifest.get("model_rules", []) if r.get("subtype")} | (declared[1] if declared else set())
    used: dict[str, str] = {}  # id -> where, the first place it appears
    for r in manifest.get("model_rules", []):
        if r.get("arch"):
            used.setdefault(r["arch"], f"model rule {r.get('kind', '?')!r}")
    for n in manifest["nodes"]:
        for p in n["inputs"] + n["outputs"]:
            for arch in ARCH_TY.findall(p["ty"]):
                used.setdefault(arch, f"{n['id']}.{p['name']} ({p['ty']})")
            filt = ((p.get("widget") or {}).get("model") or {}).get("arch")
            if filt and filt not in subtypes:
                used.setdefault(filt, f"{n['id']}.{p['name']} (model filter)")
        for tp in n.get("type_params", []):
            kind = tp.get("kind")
            bound = kind["arch"].get("bound") if isinstance(kind, dict) and isinstance(kind.get("arch"), dict) else None
            if bound:
                used.setdefault(bound, f"{n['id']} type parameter {tp['name']}")
    known = own | (declared[0] if declared else set())
    missing = [(a, where) for a, where in sorted(used.items()) if a not in known and a.split(".")[0] not in known]
    certain = declared is not None and not manifest.get("requires")
    lines = [f"architecture {a!r} is used by {where} but no plugin declares it: add it to [tool.graft] archs (an `archs` entry below another table's header is not read)" for a, where in missing]
    return Report(lines if certain else [], [] if certain else lines)


def _packages(manifest: dict[str, Any]) -> set[str]:
    """The top-level packages of the plugin's nodes."""
    return {n["implementations"][0]["entry"].partition(":")[0].partition(".")[0] for n in manifest["nodes"]}


def _in_graft(plugin_dir: Path) -> bool:
    """The plugin is one of Graft's own: it lies in the `python` folder this SDK is in."""
    return Path(graft.__file__).resolve().parents[3] in plugin_dir.resolve().parents


# Registered for an architecture, under its id.
OF_ARCH = ("guide mapper", "LoRA reader", "model family")


def _registered(packages: set[str]) -> list[tuple[str, str]]:
    """`(what it is, the name)` of everything else the plugin registers under a name: sampler hooks and extensions, text recipes, VAEs, families
    and what goes with a family, caches."""
    owners = sys.modules.get("graft_core.owners")  # there once a plugin uses the toolkit
    taken = owners.taken() if owners else {}
    taken |= {("cache", held.key): held.package for held in held_caches()}
    return sorted(key for key, package in taken.items() if package in packages)


def _check_prefixes(manifest: dict[str, Any], plugin_dir: Path, installed: list[dict[str, Any]], unprefixed: list[str]) -> list[str]:
    """Names without a prefix belong to Graft's own packs. Another plugin starts its architectures, model kinds, loaders, opaque kinds and
    whatever else it registers with its name or its package name, so that two plugins never mean different things by one name. The app loads
    a plugin that does not (some were made before this rule); only this check refuses it. `unprefixed`: the names a plugin had
    before the rule and keeps, because saved workflows hold them (`[tool.graft].unprefixed`)."""
    name = manifest["name"]
    if name.startswith("graft."):
        return [] if _in_graft(plugin_dir) else [f"plugin name {name!r}: names that start with 'graft.' are Graft's own; choose another, e.g. 'yourname.{name[6:]}'"]
    packages = _packages(manifest)
    prefixes = sorted({name, *packages})

    def own(value: str) -> bool:
        return any(value == p or value.startswith((p + ".", p + "/")) for p in (*prefixes, *unprefixed))

    def line(what: str, value: str) -> str:
        return f"{what} {value!r} has no prefix of this plugin, so it may mean something else in another one: start it with {' or '.join(repr(p + '.') for p in prefixes)}, or list it in [tool.graft].unprefixed when saved workflows hold it"

    archs = {a["id"] for m in installed for a in m.get("archs", [])}

    def own_arch(arch: str) -> bool:
        return own(arch) or any(own(arch[len(a) + 1:]) for a in archs if arch.startswith(a + "."))  # `sdxl.myplugin`: its own kind of a known family

    declared = {a["id"] for a in manifest["archs"]}
    previews = plugin_dir / "preview_matrices.json"
    of_arch = [(what, name) for what, name in _registered(packages) if what in OF_ARCH]
    out = [line("architecture", a["id"]) for a in manifest["archs"] if not own_arch(a["id"])]
    try:
        of_arch += [("latent preview", arch) for arch in (json.loads(previews.read_text(encoding="utf-8")) if previews.is_file() else ())]
    except ValueError as e:
        out.append(f"{previews.name} cannot be read: {e}")
    out += [line(f"{what} for", arch) for what, arch in of_arch if arch not in declared and not own_arch(arch)]
    out += [line(what, name) for what, name in _registered(packages) if what not in OF_ARCH and not own(name)]
    if any(m.get("name") == "graft.core" for m in installed):  # else nobody knows which kinds there are
        known = FOLDER_KINDS | {k for m in installed for k in _model_kinds(m)}
        out += [line("model kind", k) for k in sorted(_model_kinds(manifest) - known) if not own(k)]
    out += [line("model loader", n) for n, fn in sorted(loaders().items()) if fn.__module__.partition(".")[0] in packages and not own(n)]
    kinds = {t["kind"] for t in manifest["opaque_types"]} | {k for k, c in opaque_classes().items() if c.__module__.partition(".")[0] in packages}
    return out + [line("opaque kind", k) for k in sorted(kinds) if not own(k)]


TOOLKIT = "graft_core.toolkit"
PACKS = "graft_core.packs"  # what Graft's own packs need beyond the toolkit
NOT_PUBLIC = ("graft_worker", "graft_core")


def _is_public_import(module: str, graft_pack: bool = False) -> bool:
    """`module` may be used by a plugin: `graft` with the names of its `__all__` and `PROVISIONAL`, the toolkit, or anything outside Graft's own
    packages; by one of Graft's packs `graft_core.packs` too."""
    top, _, rest = module.partition(".")
    if top == "graft":
        return not rest or rest in graft.__all__ or rest in graft.PROVISIONAL
    return module == TOOLKIT or module.startswith(TOOLKIT + ".") or top not in NOT_PUBLIC or (graft_pack and module == PACKS)


def _sdk_names(node: ast.Attribute, sdk: set[str]) -> Iterator[tuple[int, str]]:
    """What `g.memory.hold_cache` and `g.Bundle` use of the SDK besides its public names, when `g` is it. One name after a `g` that is no name
    of the SDK's own making (`g.values()`) may be another `g`, so a module counts only with a name of it behind."""
    inner = node.value
    if isinstance(inner, ast.Name) and inner.id in sdk and node.attr in ("Bundle", "declarations", "opaque_classes"):
        yield node.lineno, f"graft.{node.attr}"
    elif isinstance(inner, ast.Attribute) and isinstance(inner.value, ast.Name) and inner.value.id in sdk and inner.attr not in graft.__all__:
        if inspect.ismodule(module := getattr(graft, inner.attr, None)) and hasattr(module, node.attr):
            yield node.lineno, f"graft.{inner.attr}.{node.attr}"


def _imports_of(tree: ast.AST) -> Iterator[tuple[int, str]]:
    """Every module a source imports, with its line: `import a.b`, `from a.b import c` (`a.b.c` when that matters: for `from graft_core import
    toolkit`, and for a name of the SDK), `importlib.import_module("a.b")` with a literal name, and `g.memory.x` after `import graft as g`."""
    sdk = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names if a.name == "graft"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.Attribute):
            yield from _sdk_names(node, sdk)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module == "graft_core" and all(a.name in ("toolkit", "packs") for a in node.names):
                yield from ((node.lineno, f"graft_core.{a.name}") for a in node.names)
            elif node.module.partition(".")[0] == "graft":
                yield from ((node.lineno, node.module if a.name == "*" else f"{node.module}.{a.name}") for a in node.names)
            else:
                yield node.lineno, node.module
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            fn = node.func
            if (fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")) in ("import_module", "__import__"):
                yield node.lineno, node.args[0].value


def _why_private(module: str) -> str:
    if module == PACKS:
        return f"imports {module}: it is for Graft's own packs and may change in any release"
    if module.partition(".")[0] != "graft":
        return (f"imports {module}: a plugin imports only 'graft' and 'graft_core.toolkit' "
                "(graft_worker, and graft_core outside the toolkit, may change in any release)")
    name = {"graft.loaders.lookup": "lookup_loader"}.get(module, module.rpartition(".")[2])
    instead = f"use graft.{name}" if name in graft.__all__ or name in graft.PROVISIONAL else "what is not among them is private"
    return f"uses {module}: 'graft' means the names that `import graft` gives (graft.__all__), its modules may change in any release: {instead}"


def _check_imports(manifest: dict[str, Any]) -> list[str]:
    """A plugin's code uses Graft only through the names of `graft` and `graft_core.toolkit`: `graft_worker`, `graft_core` outside the
    toolkit, and the modules `graft` is made of may change in any release. The core pack itself is `graft_core`, so it may import its own modules. Looks at the
    source files of every package that holds a node, tests and development code beside them not included."""
    packages = _packages(manifest)
    graft_pack = manifest.get("name", "").startswith("graft.")
    out = [f"{where}:{line} {_why_private(module)}" for where, tree in _sources(manifest) for line, module in _imports_of(tree)
           if module.partition(".")[0] not in packages and not _is_public_import(module, graft_pack)]
    return out + [f"{where}:{line} uses {module}.{name}, which is not among the names of that module (its __all__ and PROVISIONAL)"
                  for where, line, module, name in _graft_names(manifest) if module.startswith(TOOLKIT + ".") and _is_private(module, name.partition(".")[0])]


def _sources(manifest: dict[str, Any]) -> Iterator[tuple[str, ast.AST]]:
    """Every source file of the packages that hold a node: its path, and what is in it."""
    for package in sorted(_packages(manifest)):
        spec = importlib.util.find_spec(package)
        if spec is None:
            continue
        roots = [Path(p) for p in spec.submodule_search_locations or []] or ([Path(spec.origin)] if spec.origin else [])
        for root in roots:
            for path in sorted([root] if root.is_file() else root.rglob("*.py")):
                try:
                    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
                except (OSError, SyntaxError, UnicodeDecodeError):
                    continue  # importing the package reports a syntax error
                yield (path.relative_to(root.parent) if path != root else Path(path.name)).as_posix(), tree


def _loaded(module: str) -> Any:
    """`graft` or a module of the toolkit; None when it cannot be imported here."""
    try:
        return importlib.import_module(module)
    except ImportError:
        return None


def _is_private(module: str, name: str) -> bool:
    """The module has the name and lists it nowhere: something it imported for itself."""
    loaded = _loaded(module)
    return hasattr(loaded, name) and name not in loaded.__all__ and name not in {n.partition(".")[0] for n in getattr(loaded, "PROVISIONAL", ())}


def _names_in(tree: ast.AST) -> Iterator[tuple[int, str]]:
    """What a source uses of Graft, as full names: `graft_core.toolkit.sampling.point`, `graft.comfy`; the keywords of a call as members of what
    is called (`graft_core.toolkit.family.FamilySpec.lora`), and those of a node's `ctx` as members of `graft.Context`."""
    means = {"ctx": "graft.Context"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            means |= {a.asname or a.name.partition(".")[0]: a.name if a.asname else a.name.partition(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            means |= {a.asname or a.name: f"{node.module}.{a.name}" for a in node.names}
            yield from ((node.lineno, f"{node.module}.{a.name}") for a in node.names if a.name != "*")

    def full(node: ast.AST) -> str:
        if isinstance(node, ast.Attribute):
            return f"{inner}.{node.attr}" if (inner := full(node.value)) else ""
        return means.get(node.id, "") if isinstance(node, ast.Name) else ""

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and (name := full(node)):
            yield node.lineno, name
        elif isinstance(node, ast.Call) and (name := full(node.func)):
            yield from ((node.lineno, f"{name}.{k.arg}") for k in node.keywords if k.arg)


def _graft_names(manifest: dict[str, Any]) -> Iterator[tuple[str, int, str, str]]:
    """`(file, line, module, name)` of what the plugin uses of `graft` and of the modules of the toolkit."""
    for where, tree in _sources(manifest):
        for line, full in dict.fromkeys(_names_in(tree)):
            if full.startswith("graft."):
                yield where, line, "graft", full[len("graft."):]
            elif full.startswith(TOOLKIT + ".") and full.count(".") > TOOLKIT.count(".") + 1:
                module, _, name = full[len(TOOLKIT) + 1:].partition(".")
                yield where, line, f"{TOOLKIT}.{module}", name


def _check_provisional(manifest: dict[str, Any], plugin_dir: Path) -> list[str]:
    """What the plugin uses that Graft does not promise: names listed as `PROVISIONAL`, and the values of other packs' opaque types."""
    if _in_graft(plugin_dir):
        return []
    places: dict[str, list[str]] = {}
    for where, line, module, name in _graft_names(manifest):
        loose = getattr(_loaded(module), "PROVISIONAL", ())
        if used := next((n for n in (name, name.partition(".")[0]) if n in loose), None):
            places.setdefault(f"{module}.{used}", []).append(f"{where}:{line}")
    for node in manifest["nodes"]:
        for port in [*node.get("inputs", []), *node.get("outputs", [])]:
            for kind in OPAQUE_TY.findall(port["ty"]):
                if kind.startswith("graft.") and kind != declaration_check.SECRET:
                    places.setdefault(f"what is in a value of Opaque<{kind}>", []).append(f"{node['id']}.{port['name']}")
    if not places:
        return []
    listed = "; ".join(f"{name} ({', '.join(at[:3])}{', ...' if len(at) > 3 else ''})" for name, at in sorted(places.items()))
    return [f"uses what is provisional, so a later 0.1.x may change it and its changelog then says how: {listed}"]


def _uses_toolkit(manifest: dict[str, Any]) -> bool:
    """Some module of the plugin imports `graft_core.toolkit`."""
    return any(m == TOOLKIT or m.startswith(TOOLKIT + ".") for _, tree in _sources(manifest) for _, m in _imports_of(tree))


REQUIREMENT = re.compile(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*\(?([^;)]*)")
RUNTIME = frozenset({"graft-sdk", "graft-worker"})


def _check_dependencies(manifest: dict[str, Any], plugin_dir: Path) -> list[str]:
    """What `[project].dependencies` should say: the versions the plugin works with. A plugin that requires another one runs
    with the package versions that one has, and is turned off when its ranges leave them out. Graft's own packs are released
    together with those versions."""
    if _in_graft(plugin_dir):
        return []
    out = []
    for req in read_tool_table(plugin_dir)[0].get("dependencies", []):
        match = REQUIREMENT.match(req)
        if "@" in req or not match or match[1].lower().replace("_", "-") in RUNTIME:
            continue
        name, spec = match[1], match[2].strip()
        exact = re.search(r"===?\s*([^\s,*]+)\s*(?:,|$)", spec)
        if exact:
            out.append(f"dependency {name} {spec!r} allows one version: a later Graft has another one, and then turns off a plugin that requires "
                       f"graft.core. Give the range that works ('{name}>={exact[1]}'); uv.lock keeps the version you tested with")
        elif not spec:
            out.append(f"dependency {name} has no version range: give the oldest version that works ('{name}>=...')")
    if "graft.core" not in manifest.get("requires", {}) and _uses_toolkit(manifest):
        out.append("the plugin imports graft_core.toolkit but does not require graft.core, so it may run in an environment without it: "
                   'add requires = { "graft.core" = "^0.1" } to [tool.graft]')
    return out


def _model_kinds(manifest: dict[str, Any]) -> set[str]:
    """Every model file kind a manifest names: in its rules, its models and its ports."""
    kinds = {r["kind"] for table in ("model_rules", "models") for r in manifest.get(table, []) if r.get("kind")}
    return kinds | {k for n in manifest.get("nodes", []) for p in n["inputs"] + n["outputs"] for k in MODEL_FILE_TY.findall(p["ty"])}


def check(plugin_dir: Path) -> Report:
    try:
        project, tool = read_tool_table(plugin_dir)
    except ManifestError as e:
        return Report([str(e)], [])
    if malformed := declaration_check.malformed_entries(tool):
        return Report(malformed, [])
    problems = list(declaration_check.table_problems(project, tool))
    try:
        current = with_lower_bounds(collect(plugin_dir))
    except ManifestError as e:
        return Report([*problems, str(e)], [])
    except Exception as e:
        if line := import_failure(e, plugin_dir):
            return Report([*problems, line], [])
        raise
    problems += declaration_check.entry_problems(current)
    if not current["name"].startswith("graft."):
        problems += declaration_check.secret_problems(current)
    ids = [f"{n['id']}@{n['version'].partition('.')[0]}" for n in current["nodes"]]  # an older major may stay beside the newer one
    problems += [f"duplicate node id {d!r}" for d in _duplicates(ids)]
    for node in current["nodes"]:
        problems += _check_node(node) + _check_entry(node)
    problems += _check_names(current, plugin_dir)
    problems += _check_imports(current)
    opaque = _check_opaque(current)
    problems += opaque.problems
    archs = _check_archs(current)
    problems += archs.problems
    installed = _installed_manifests()
    problems += _check_prefixes(current, plugin_dir, installed, tool.get("unprefixed", []))

    written_path = plugin_dir / MANIFEST_FILE
    if not written_path.is_file():
        problems.append(f"{MANIFEST_FILE} is missing: run `python -m graft build-manifest <plugin dir>`")
    else:
        written = same_bounds(json.loads(written_path.read_text(encoding="utf-8")), current, tool)
        if written.get("manifest_hash") != current["manifest_hash"]:
            problems.append(STALE)
        elif {k: v for k, v in written.items() if k != "code_hash"} != {k: v for k, v in current.items() if k != "code_hash"}:
            problems.append(STALE + " (metadata changed)")
    handles = {t["kind"] for m in [current, *installed] for t in m.get("opaque_types", []) if t.get("handle")}
    unlisted = [line for node in current["nodes"] for line in _unlisted_models(node, handles)]
    return Report(problems, opaque.warnings + archs.warnings + unlisted + _check_dependencies(current, plugin_dir) + _check_categories(current)
                  + _check_provisional(current, plugin_dir)
                  + list(declaration_check.case_warnings(current)))
