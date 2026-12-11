"""Build and check `leaxer-plugin.json` from a plugin's declarations.

Plugin metadata lives in the plugin's pyproject.toml under [tool.leaxer]:
    name, title, license, sdk, requires {plugin: semver range}, modules (imported to collect
    declarations), environment {group, python, torch_indexes}, archs [{id, parent, title, latent}],
    opaque_types [{kind, title, description}], subgraph_nodes [{id, version, file}].
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

from leaxer.decl import declarations

MANIFEST_FILE = "leaxer-plugin.json"
MANIFEST_VERSION = 1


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


def collect(plugin_dir: Path) -> dict[str, Any]:
    meta = tomllib.loads((plugin_dir / "pyproject.toml").read_text())
    tool = meta["tool"]["leaxer"]
    src = plugin_dir / "src"
    sys.path.insert(0, str(src))
    for module in tool["modules"]:
        importlib.import_module(module)
    prefix = tuple(m.split(".")[0] for m in tool["modules"])
    nodes = [d.spec for d in declarations() if d.spec["implementations"][0]["entry"].startswith(prefix)]
    env = tool.get("environment", {})
    return {
        "manifest_version": MANIFEST_VERSION,
        "name": tool["name"],
        "version": meta["project"]["version"],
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


def build(plugin_dir: Path) -> Path:
    manifest = collect(plugin_dir)
    out = plugin_dir / MANIFEST_FILE
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return out


def check(plugin_dir: Path) -> list[str]:
    """Import + declaration/manifest consistency, no GPU. Returns problems (empty = ok)."""
    problems = []
    current = collect(plugin_dir)
    written = json.loads((plugin_dir / MANIFEST_FILE).read_text())
    if written.get("manifest_hash") != current["manifest_hash"]:
        problems.append("leaxer-plugin.json is stale: run `python -m leaxer build-manifest`")
    return problems
