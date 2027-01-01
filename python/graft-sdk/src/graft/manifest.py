"""Build `graft-plugin.json` from a plugin's declarations.

Plugin metadata lives in the plugin's pyproject.toml under [tool.graft]:
    name, title, license, sdk and requires {plugin: semver range} (see `with_lower_bounds`: without `sdk` the manifest asks for the SDK
    that built it, or a later 0.1.x), modules (imported to collect declarations), environment {group, python, torch_indexes, on_demand {package, license, why}: built only
    for a user who wants it, after a question naming the package}, archs [{id, parent, title, latent}],
    opaque_types [{kind, title, description}], subgraph_nodes [{id, version, file}],
    modules may be globs: `*` one module name part, `**` any number of parts (`"graft_core.**.nodes"` imports every
    `nodes` module under graft_core, so a new folder needs no pyproject edit),
    unprefixed [names without the plugin's prefix that it had before 0.1.0 and keeps, for `graft check`],
    category_labels {category path or segment = display label} (e.g. "image/io" = "Image I/O", "io" = "I/O"),
    model_rules [{kind, arch, subtype, capabilities, prefixes, tensors [{name, shape}], description}] (header rules
    that tell the model registry which files are the plugin's; -1 in a shape is any size; folder = true
    makes a rule for model folders, which may also match config = {field = value} and files = [patterns]),
    models [...] (models Graft downloads for the user: see `graft.model_decl`),
    cards [...] (how the model library shows them: see `graft.card_decl`).

The samplers a plugin registers (`graft_core.toolkit.sampling.register_sampler`) are written as samplers [{name}].

Modules may declare archs, model rules, models, cards and category labels in code too (`g.arch_spec`, `g.model_rule`,
`g.declare_model`, `g.declare_card`, `g.category_label`); they are merged after the pyproject entries, and an arch declared twice is an
error.

Nodes are written ordered by id and hashed in that order, so neither the order of `modules` nor the order in
which a process imported them changes the manifest or its hash.

Consistency checks live in `graft.manifest_check`.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import sys
import time
import tomllib
import traceback
from pathlib import Path
from typing import Any

import graft
from graft import card_decl, model_decl
from graft.decl import declarations, plugin_declarations

MANIFEST_FILE = "graft-plugin.json"
MANIFEST_VERSION = 1
REQUIRED_TOOL_KEYS = ("name", "title", "modules")


class ManifestError(Exception):
    """The plugin's pyproject or declarations cannot produce a manifest."""


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def manifest_hash(nodes: list[dict[str, Any]]) -> str:
    """sha256 over the canonical node list ordered by id. Computed in Python at build time and again at
    worker start (the Rust registry checks the same); a mismatch means the manifest is stale."""
    return hashlib.sha256(canonical(sorted(nodes, key=lambda n: n["id"]))).hexdigest()


def interface_hash(nodes: list[dict[str, Any]]) -> str:
    """sha256 over what a run needs host and worker to agree on, per node: its entries, id and version, the name,
    type and list flag of every input, the name and type of every output. The worker refuses a plugin only when this
    differs from the host's, so a text the SDK itself writes may change. The Rust twin: `graft_types::interface_hash`."""

    def ty(port: dict[str, Any]) -> str:
        return "".join(port["ty"].split())

    rows = [[n["id"], n["version"], [i["entry"] for i in n["implementations"]],
             sorted([p["name"], ty(p), p.get("variadic") is not None] for p in n["inputs"]),
             sorted([p["name"], ty(p)] for p in n["outputs"])]
            for n in sorted(nodes, key=lambda n: (n["id"], n["version"]))]
    return hashlib.sha256(canonical(rows)).hexdigest()


def labels_for(category: str, table: dict[str, str]) -> dict[str, str]:
    """The entries of a category label table that apply to `category`: its path prefixes
    (`image`, `image/io`) and its single segments (`io`)."""
    parts = [s for s in category.split("/") if s]
    keys = {"/".join(parts[: i + 1]) for i in range(len(parts))} | set(parts)
    return {k: v for k, v in sorted(table.items()) if k in keys}


def _with_labels(spec: dict[str, Any], table: dict[str, str]) -> dict[str, Any]:
    labels = labels_for(spec["category"], table) | spec.get("category_labels", {})
    if not labels:
        return spec
    return {**spec, "category_labels": dict(sorted(labels.items()))}


def code_hash(src_dir: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in src_dir.rglob("*.py") if "__pycache__" not in p.parts):
        h.update(f.relative_to(src_dir).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def read_tool_table(plugin_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The plugin's [project] and [tool.graft] tables, with readable errors for what is missing."""
    path = plugin_dir / "pyproject.toml"
    if not path.is_file():
        raise ManifestError(f"{plugin_dir}: no pyproject.toml (is this a plugin directory?)")
    meta = tomllib.loads(path.read_text(encoding="utf-8"))
    tables = meta.get("tool", {})
    tool = tables.get("graft")
    if tool is None:
        raise ManifestError(f"{path}: missing the [tool.graft] table")
    missing = [k for k in REQUIRED_TOOL_KEYS if k not in tool]
    if missing:
        raise ManifestError(f"{path}: [tool.graft] is missing {', '.join(missing)}")
    if "version" not in meta.get("project", {}):
        raise ManifestError(f"{path}: [project] has no version")
    return meta["project"], tool


def import_failure(e: Exception, plugin_dir: Path) -> str | None:
    """One line for what the plugin's own code raised while it was imported: its file and line, and the reason. None for
    an exception that did not come from the plugin."""
    root = plugin_dir.resolve()
    own = [f"{f.filename}:{f.lineno}" for f in traceback.extract_tb(e.__traceback__) if root in Path(f.filename).resolve().parents]
    if isinstance(e, SyntaxError) and e.filename:
        own.append(f"{e.filename}:{e.lineno}")
    elif not own and isinstance(e, ImportError):  # a name in `modules` that is no module
        own.append(str(plugin_dir / "pyproject.toml"))
    return f"{own[-1]}: {type(e).__name__}: {' '.join(str(e).split())}" if own else None


def _package(spec: dict[str, Any]) -> str:
    """The top-level package a node's function is in."""
    return spec["implementations"][0]["entry"].partition(":")[0].partition(".")[0]


def collect(plugin_dir: Path) -> dict[str, Any]:
    """Import the plugin's modules by path and return the manifest as a dict."""
    plugin_dir = plugin_dir.resolve()
    project, tool = read_tool_table(plugin_dir)
    src = plugin_dir / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    modules = expand_modules(tool["modules"], src)
    for module in modules:
        importlib.import_module(module)
    packages = tuple(m.split(".")[0] for m in tool["modules"])
    decls = plugin_declarations(packages)
    tool = _merged(tool, decls, plugin_dir)
    labels = _category_labels(tool, plugin_dir)
    nodes = sorted((_with_labels(d.spec, labels) for d in declarations() if _package(d.spec) in packages),
                   key=lambda n: n["id"])
    env = tool.get("environment", {})
    models, cards = _models(tool, plugin_dir)
    return {
        "manifest_version": MANIFEST_VERSION,
        "name": tool["name"],
        "version": project["version"],
        "title": tool["title"],
        "license": tool.get("license", ""),
        "sdk": tool.get("sdk") or this_sdk(),
        "requires": tool.get("requires", {}),
        "environment": {
            "kind": "python",
            "python": env.get("python", "3.13"),
            "group": env.get("group", "torch"),
            "lock": "uv.lock",
            "torch": {"indexes": env.get("torch_indexes", [])} if env.get("torch_indexes") else None,
            **({"on_demand": dict(env["on_demand"])} if env.get("on_demand") else {}),
        },
        "archs": tool.get("archs", []),
        "opaque_types": tool.get("opaque_types", []),
        "nodes": nodes,
        "subgraph_nodes": [_subgraph_node(n) for n in tool.get("subgraph_nodes", [])],
        **({"category_labels": labels} if labels else {}),
        **({"model_rules": rules} if (rules := _model_rules(tool, plugin_dir)) else {}),
        **({"models": models} if models else {}),
        **({"cards": cards} if cards else {}),
        **({"samplers": samplers} if (samplers := _samplers(tool["name"], packages, plugin_dir)) else {}),
        "manifest_hash": manifest_hash(nodes),
        "code_hash": code_hash(src),
    }


def this_sdk() -> str:
    """The SDK range of a plugin that names none: the version it is built with, or a later one of the same minor. What this SDK has may be
    missing in an older one, and a Graft that is too old then turns the plugin off with the reason."""
    major, minor = graft.__version__.split(".")[:2]
    return f">={graft.__version__}, <{major}.{int(minor) + 1}"


def installed_manifests() -> list[dict[str, Any]]:
    """The manifests of the Graft packs this environment can import: a pack's source folder is `<pack>/src` (or a
    `dev` folder beside it), and its written manifest sits next to it. Nothing is listed by hand, so a pack added to
    Graft (or installed by the user) is known as soon as it is importable."""
    out: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for entry in sys.path:
        try:
            manifest = Path(entry or ".").resolve().parent / MANIFEST_FILE
            if manifest in seen or not manifest.is_file():
                continue
            seen.add(manifest)
            out.append(json.loads(manifest.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return out


def with_lower_bounds(manifest: dict[str, Any]) -> dict[str, Any]:
    """`requires = { "graft.core" = "^0.1" }` means the core pack the plugin was built beside, or a later 0.1.x: the toolkit of an older one
    may lack what the plugin uses. An author who knows better writes the patch version (`^0.1.0`). Graft's own packs ship together."""
    short = {name: r for name, r in manifest["requires"].items() if name.startswith("graft.") and re.fullmatch(r"\^\d+\.\d+", r)}
    if not short or manifest["name"].startswith("graft."):
        return manifest
    versions = {m.get("name"): str(m.get("version")) for m in installed_manifests()}
    raised = {name: f"^{versions[name]}" for name, r in short.items() if versions.get(name, "").startswith(r[1:] + ".")}
    return {**manifest, "requires": {**manifest["requires"], **raised}}


_BOUND = re.compile(r"(>=|\^)(\d+)\.(\d+)\.(\d+)(.*)")


def same_bounds(written: dict[str, Any], current: dict[str, Any], tool: dict[str, Any]) -> dict[str, Any]:
    """`written` with the bounds of `current` where it only names an older patch version that the SDK filled in: a manifest is not stale
    because its author has updated Graft since."""

    def older(a: Any, b: Any) -> bool:
        was, now = _BOUND.fullmatch(str(a)), _BOUND.fullmatch(str(b))
        return bool(was and now) and was.group(1, 2, 3, 5) == now.group(1, 2, 3, 5) and int(was[4]) < int(now[4])

    out = dict(written)
    if not tool.get("sdk") and older(written.get("sdk"), current["sdk"]):
        out["sdk"] = current["sdk"]
    ranges = {name: current["requires"][name] if current["requires"].get(name) != tool.get("requires", {}).get(name) and older(r, current["requires"].get(name)) else r
              for name, r in written.get("requires", {}).items()}
    return {**out, "requires": ranges} if "requires" in out else out


def _subgraph_node(entry: dict[str, Any]) -> dict[str, Any]:
    """`was` is the author's word, as in `g.node`; the manifest says `aliases`."""
    return {("aliases" if k == "was" else k): v for k, v in entry.items()}


def expand_modules(patterns: list[str], src: Path) -> list[str]:
    """The modules to import: plain names as given, globs matched against the module files under `src` (sorted)."""
    out: list[str] = []
    found: list[str] | None = None
    for pattern in patterns:
        if "*" not in pattern and "?" not in pattern:
            out.append(pattern)
            continue
        if found is None:
            found = sorted({_module_name(p, src) for p in src.rglob("*.py") if "__pycache__" not in p.parts} - {""})
        path_pattern = pattern.replace(".", "/")
        out.extend(m for m in found if model_decl.glob_match(path_pattern, m.replace(".", "/")))
    return list(dict.fromkeys(out))


def _module_name(path: Path, src: Path) -> str:
    parts = list(path.relative_to(src).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _merged(tool: dict[str, Any], decls: dict[str, list[Any]], plugin_dir: Path) -> dict[str, Any]:
    """[tool.graft] with the declarations made in code appended (archs, model_rules, models, cards, category_labels)."""
    if not any(decls.values()):
        return tool
    out = dict(tool)
    archs = [*tool.get("archs", []), *decls["archs"]]
    seen: set[str] = set()
    for a in archs:
        if a["id"] in seen:
            raise ManifestError(f"{plugin_dir}: arch {a['id']!r} is declared twice (pyproject archs and g.arch_spec)")
        seen.add(a["id"])
    out["archs"] = archs
    out["model_rules"] = [*tool.get("model_rules", []), *decls["model_rules"]]
    for table in ("models", "cards"):
        out[table] = [*tool.get(table, []), *decls[table]]
    labels = dict(tool.get("category_labels", {}))
    for path, label in decls["category_labels"]:
        if labels.get(path, label) != label:
            raise ManifestError(f"{plugin_dir}: category {path!r} has two labels ({labels[path]!r} and {label!r})")
        labels[path] = label
    out["category_labels"] = labels
    return out


def _category_labels(tool: dict[str, Any], plugin_dir: Path) -> dict[str, str]:
    table = tool.get("category_labels", {})
    if not isinstance(table, dict) or not all(isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in table.items()):
        raise ManifestError(f"{plugin_dir / 'pyproject.toml'}: [tool.graft].category_labels maps category paths or segments to non-empty labels")
    bad = [k for k in table if k != k.lower() or not k.strip("/") or " " in k]
    if bad:
        raise ManifestError(f"{plugin_dir / 'pyproject.toml'}: category_labels keys are lowercase category ids, got {', '.join(sorted(bad))}")
    return dict(sorted(table.items()))


def _samplers(plugin: str, packages: tuple[str, ...], plugin_dir: Path) -> list[dict[str, Any]]:
    """What the plugin's modules registered with the toolkit's `register_sampler`. The name says whose it is: a workflow that uses it names the
    plugin it needs."""
    owners = sys.modules.get("graft_core.owners")  # there once a plugin uses the toolkit
    names = sorted(name for (what, name), package in (owners.taken() if owners else {}).items() if what == "sampler" and package in packages)
    if bad := [name for name in names if name.partition("/")[0] != plugin]:
        raise ManifestError(f"{plugin_dir}: the sampler {bad[0]!r} must be called by the plugin's name, a slash and a word: {plugin + '/' + bad[0].rpartition('/')[2]!r}")
    return [{"name": name} for name in names]


def _models(tool: dict[str, Any], plugin_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The declared models and their cards."""
    where = str(plugin_dir / "pyproject.toml")
    try:
        models = model_decl.models(tool, where)
        return models, card_decl.cards(tool, models, where)
    except model_decl.DeclError as e:
        raise ManifestError(str(e)) from None


def _model_rules(tool: dict[str, Any], plugin_dir: Path) -> list[dict[str, Any]]:
    """`[[tool.graft.model_rules]]`: header rules that tell the registry which files are the plugin's."""
    where = f"{plugin_dir / 'pyproject.toml'}: [[tool.graft.model_rules]]"
    rules = tool.get("model_rules", [])
    if not isinstance(rules, list):
        raise ManifestError(f"{where} must be an array of tables")
    out = []
    for i, rule in enumerate(rules):
        if not isinstance(rule, dict) or not isinstance(rule.get("kind"), str) or not rule["kind"]:
            raise ManifestError(f"{where} entry {i} needs a kind")
        tensors = rule.get("tensors", [])
        folder_only = bool(rule.get("folder")) and (rule.get("config") or rule.get("files"))
        if not isinstance(tensors, list) or (not tensors and not folder_only) or not all(isinstance(t, dict) and isinstance(t.get("name"), str) for t in tensors):
            raise ManifestError(f"{where} entry {i} needs tensors = [{{ name = ..., shape = [...] }}, ...] (a folder rule may use config or files instead)")
        if not isinstance(rule.get("config", {}), dict) or not all(isinstance(p, str) for p in rule.get("files", [])):
            raise ManifestError(f"{where} entry {i}: config is a table of config.json fields, files a list of path patterns")
        unknown = set(rule) - {"kind", "arch", "subtype", "capabilities", "prefixes", "tensors", "description", "folder", "config", "files"}
        if unknown:
            raise ManifestError(f"{where} entry {i} has unknown keys {', '.join(sorted(unknown))}")
        # TOML has no null: a negative size in a shape means "any size".
        norm = [{"name": t["name"], **({"shape": [d if d >= 0 else None for d in t["shape"]]} if "shape" in t else {})} for t in tensors]
        out.append({**rule, "tensors": norm} if norm else {k: v for k, v in rule.items() if k != "tensors"})
    return out


def render(manifest: dict[str, Any]) -> str:
    return json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"


def build(plugin_dir: Path, out: Path | None = None) -> tuple[Path, dict[str, Any]]:
    """Write the manifest (default: `<plugin dir>/graft-plugin.json`) atomically; same input, same bytes.
    Returns the path and the manifest."""
    built = with_lower_bounds(collect(plugin_dir))
    text = render(built)
    target = out or plugin_dir / MANIFEST_FILE
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    _replace(tmp, target)
    return target, built


def _replace(src: Path, dst: Path) -> None:
    """`os.replace`, retried on Windows for about 2.5 s: there a file another process (the host reading the
    manifest, a scanner) has open cannot be replaced for that moment (PermissionError, WinError 5 or 32)."""
    pause = 0.02
    for _ in range(9 if sys.platform == "win32" else 0):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            time.sleep(pause)
            pause = min(pause * 2, 0.5)
    os.replace(src, dst)
