"""`python -m leaxer check <plugin dir>`: import the plugin and verify that declarations, the written
manifest and the plugin's opaque classes agree. No GPU, no torch."""

from __future__ import annotations

import importlib
import inspect
import json
import re
from pathlib import Path
from typing import Any, NamedTuple

from leaxer.manifest import MANIFEST_FILE, ManifestError, collect
from leaxer.opaque_registry import opaque_classes

OPAQUE_TY = re.compile(r"Opaque<([^<>]+)>")
STALE = "leaxer-plugin.json is stale: run `python -m leaxer build-manifest <plugin dir>`"


class Report(NamedTuple):
    problems: list[str]
    warnings: list[str]


def _duplicates(names: list[str]) -> list[str]:
    return sorted({n for n in names if names.count(n) > 1})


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
    for p in ins + outs:
        ty = p["ty"]
        if ty.count("<") != ty.count(">"):
            out.append(f"{nid}: port {p['name']!r} has an unbalanced type {ty!r}")
    return out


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
    registered = opaque_classes()
    prefix = manifest["name"] + "."
    problems, warnings = [], []
    for kind in sorted(k for k in registered if k.startswith(prefix) and k not in declared):
        problems.append(f"opaque class {kind!r} is registered but not listed in [tool.leaxer].opaque_types")
    for kind in sorted(declared - registered.keys()):
        warnings.append(f"opaque type {kind!r} is declared but no class is registered yet")
    used = {k for n in manifest["nodes"] for p in n["inputs"] + n["outputs"] for k in OPAQUE_TY.findall(p["ty"])}
    for kind in sorted(k for k in used if k.startswith(prefix) and k not in declared):
        problems.append(f"nodes use Opaque<{kind}>, which is not listed in [tool.leaxer].opaque_types")
    return Report(problems, warnings)


def check(plugin_dir: Path) -> Report:
    try:
        current = collect(plugin_dir)
    except ManifestError as e:
        return Report([str(e)], [])
    problems: list[str] = []
    ids = [n["id"] for n in current["nodes"]]
    problems += [f"duplicate node id {d!r}" for d in _duplicates(ids)]
    for node in current["nodes"]:
        problems += _check_node(node) + _check_entry(node)
    opaque = _check_opaque(current)
    problems += opaque.problems

    written_path = plugin_dir / MANIFEST_FILE
    if not written_path.is_file():
        problems.append(f"{MANIFEST_FILE} is missing: run `python -m leaxer build-manifest <plugin dir>`")
    else:
        written = json.loads(written_path.read_text(encoding="utf-8"))
        if written.get("manifest_hash") != current["manifest_hash"]:
            problems.append(STALE)
        elif {k: v for k, v in written.items() if k != "code_hash"} != {k: v for k, v in current.items() if k != "code_hash"}:
            problems.append(STALE + " (metadata changed)")
    return Report(problems, opaque.warnings)
