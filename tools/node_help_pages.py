"""Writes a help page (docs/nodes/<Id>.md, opened with F1 on a selected node) for every node of the built-in packs
that has none yet, from the node catalog: title, description, inputs and outputs. Pages that exist are kept, so a page
written by hand replaces the generated one for good.

    python tools/node_help_pages.py <graft binary> [--check]

With --check nothing is written: a node of those packs without a page is an error (CI runs it).

Python packs get their pages in their plugin folder (python/plugins/<pack>/docs/nodes/); the Rust packs graft.std
and graft.flow in crates/graft-std/docs/nodes/, which the app embeds.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUST = {"graft.std", "graft.flow"}
# What a list input's line says besides its description.
PARTS = ("A list, at least {least}: the \"Add\" row under the last one adds another (a click, a wire dropped on it, or Alt+A with "
         "the node selected); the x on a row takes it out and the ones below move up.")


def pack_dirs() -> dict[str, Path]:
    out = {}
    for manifest in sorted((ROOT / "python" / "plugins").glob("*/graft-plugin.json")):
        out[json.loads(manifest.read_text(encoding="utf-8"))["name"]] = manifest.parent
    return out


def value(v) -> str:
    return json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else (v if v else '""')


def page(spec: dict, plugin: str) -> str:
    lines = [f"# {spec['title']}", ""]
    if spec.get("description"):
        lines += [spec["description"], ""]
    if spec.get("deprecated"):
        lines += [f"Old workflows still run with this node, but it is hidden from Add Node: {spec['deprecated']}.", ""]
    if spec.get("inputs"):
        lines += ["## Inputs", ""]
        for i in spec["inputs"]:
            facts = [f"`{i['ty']}`"]
            if i.get("optional"):
                facts.append("optional")
            if i.get("default") is not None:
                facts.append(f"default {value(i['default'])}")
            if i.get("advanced"):
                facts.append("advanced")
            text = f"- **{i.get('label') or i['name']}** ({', '.join(facts)})"
            said = [i["description"]] if i.get("description") else []
            if i.get("variadic"):
                said.append(PARTS.format(least=i["variadic"].get("min", 1)))
            lines.append(text + (f": {' '.join(said)}" if said else ""))
        lines.append("")
    if spec.get("outputs"):
        lines += ["## Outputs", ""]
        lines += [f"- **{o.get('label') or o['name']}** (`{o['ty']}`)" for o in spec["outputs"]]
        lines.append("")
    lines.append(f"Node type `{plugin}@{spec['version']}/{spec['id']}`, category `{spec['category']}`.")
    return "\n".join(lines) + "\n"


def main(binary: str, check: bool = False) -> None:
    dirs = pack_dirs()
    missing = []
    listed = subprocess.run([binary, "nodes", "list"], check=True, capture_output=True, text=True).stdout.splitlines()
    written = 0

    def describe(line: str) -> dict:
        return json.loads(subprocess.run([binary, "nodes", "describe", line.split("\t")[0]], check=True, capture_output=True, text=True).stdout)

    with ThreadPoolExecutor(os.cpu_count()) as pool:  # each starts Graft, which takes most of a second when it is built for tests
        specs = list(pool.map(describe, listed))
    for line, spec in zip(listed, specs):
        ty = line.split("\t")[0]
        plugin = ty.split("@")[0]
        if plugin in RUST:
            folder = ROOT / "crates" / "graft-std" / "docs" / "nodes"
        elif plugin in dirs:
            folder = dirs[plugin] / "docs" / "nodes"
        else:
            continue
        target = folder / f"{spec['id']}.md"
        if target.exists():
            continue
        if check:
            missing.append(str(target.relative_to(ROOT)))
            continue
        folder.mkdir(parents=True, exist_ok=True)
        target.write_text(page(spec, plugin), encoding="utf-8")
        written += 1
    if check:
        if missing:
            sys.exit("nodes without a help page (python tools/node_help_pages.py <graft binary> writes them):\n  " + "\n  ".join(sorted(missing)))
        print(f"every node of the built-in packs has a help page ({len(listed)} listed)")
        return
    print(f"{written} page(s) written")


if __name__ == "__main__":
    main(sys.argv[1], "--check" in sys.argv[2:])
