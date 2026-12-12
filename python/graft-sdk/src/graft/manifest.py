"""Build `graft-plugin.json` from a plugin's declarations.

Plugin metadata lives in the plugin's pyproject.toml under [tool.graft]:
    name, title, license, sdk, requires {plugin: semver range}, modules (imported to collect
    declarations), environment {group, python, torch_indexes}, archs [{id, parent, title, latent}],
    opaque_types [{kind, title, description}], subgraph_nodes [{id, version, file}].

Consistency checks live in `graft.manifest_check`.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import tomllib
from pathlib import Path
from typing import Any

from graft import legacy
from graft.decl import declarations

MANIFEST_FILE = "graft-plugin.json"
MANIFEST_VERSION = 1
REQUIRED_TOOL_KEYS = ("name", "title", "modules")


class ManifestError(Exception):
    """The plugin's pyproject or declarations cannot produce a manifest."""


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def manifest_hash(nodes: list[dict[str, Any]]) -> str:
    """sha256 over the canonical node list. Computed in Python at build time and again at worker
    start; a mismatch means the manifest is stale and the worker refuses the plugin."""
    return hashlib.sha256(canonical(nodes)).hexdigest()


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
    # A plugin written before the rename keeps its old [tool] table.
    tool = tables.get("graft") or tables.get(legacy.OLD_TOOL_TABLE)
    if tool is None:
        raise ManifestError(f"{path}: missing the [tool.graft] table")
    missing = [k for k in REQUIRED_TOOL_KEYS if k not in tool]
    if missing:
        raise ManifestError(f"{path}: [tool.graft] is missing {', '.join(missing)}")
    if "version" not in meta.get("project", {}):
        raise ManifestError(f"{path}: [project] has no version")
    return meta["project"], tool


def collect(plugin_dir: Path) -> dict[str, Any]:
    """Import the plugin's modules by path and return the manifest as a dict."""
    plugin_dir = plugin_dir.resolve()
    project, tool = read_tool_table(plugin_dir)
    src = plugin_dir / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    for module in tool["modules"]:
        importlib.import_module(module)
    prefix = tuple(m.split(".")[0] for m in tool["modules"])
    nodes = [d.spec for d in declarations() if d.spec["implementations"][0]["entry"].startswith(prefix)]
    env = tool.get("environment", {})
    return {
        "manifest_version": MANIFEST_VERSION,
        "name": tool["name"],
        "version": project["version"],
        "title": tool["title"],
        "license": tool.get("license", ""),
        "sdk": tool.get("sdk", ">=0.1, <0.2"),
        "requires": tool.get("requires", {}),
        "environment": {
            "kind": "python",
            "python": env.get("python", "3.13"),
            "group": env.get("group", "torch"),
            "lock": "uv.lock",
            "torch": {"indexes": env.get("torch_indexes", [])} if env.get("torch_indexes") else None,
        },
        "archs": tool.get("archs", []),
        "opaque_types": tool.get("opaque_types", []),
        "nodes": nodes,
        "subgraph_nodes": tool.get("subgraph_nodes", []),
        "manifest_hash": manifest_hash(nodes),
        "code_hash": code_hash(src),
    }


def render(manifest: dict[str, Any]) -> str:
    return json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"


def build(plugin_dir: Path, out: Path | None = None) -> Path:
    """Write the manifest (default: `<plugin dir>/graft-plugin.json`) atomically; same input, same bytes."""
    text = render(collect(plugin_dir))
    target = out or plugin_dir / MANIFEST_FILE
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)
    return target
