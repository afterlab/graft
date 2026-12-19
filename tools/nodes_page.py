"""Rebuilds docs/nodes.md, the table of every built-in node, from the node catalog.

    python tools/nodes_page.py <graft binary> [--check]

Counts, titles, types and descriptions come from the catalog. A node on the page keeps its section and place, so a
section can be renamed or moved by hand and stays so; a node that is new goes to the section its category names, after
the ones there, and a node that is gone is dropped. With --check nothing is written and a page that is out of date is
an error.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

from node_help_pages import ROOT, RUST, pack_dirs

PAGE = ROOT / "docs" / "nodes.md"
HEAD = "| Node | Type | What it does |\n|---|---|---|"
ROW = re.compile(r"^\| .*? \| `([\w.]+)@[\d.]+/(\w+)` \|")


def label(path: list[str], names: dict[str, str]) -> str:
    """What the app calls the last part of a category path."""
    return names.get("/".join(path)) or re.sub(r"[_-]", " ", path[-1]).title()


def anchor(title: str) -> str:
    return re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")


def sections(old: str) -> dict[str, dict[str, list[tuple[str, str]]]]:
    """Section, sub-section and the (pack, id) of the nodes in it, as the page has them now."""
    out: dict[str, dict[str, list[tuple[str, str]]]] = {}
    top = sub = ""
    for line in old.splitlines():
        if line.startswith("## "):
            top, sub = line[3:].strip(), ""
            out[top] = {}
        elif line.startswith("### "):
            sub = line[4:].strip()
        elif m := ROW.match(line):
            out[top].setdefault(sub, []).append(m.groups())
    return out


def page(binary: str, old: str) -> str:
    listed = subprocess.run([binary, "nodes", "list", "--json"], check=True, capture_output=True, text=True, encoding="utf-8").stdout
    packs = pack_dirs()
    names: dict[str, str] = {}
    for folder in packs.values():
        names |= json.loads((folder / "graft-plugin.json").read_text(encoding="utf-8")).get("category_labels", {})
    nodes: dict[tuple[str, str], dict] = {}
    for n in json.loads(listed):
        plugin, _, rest = n["ty"].partition("@")
        if plugin in packs or plugin in RUST:
            nodes[plugin, rest.split("/")[1]] = n
    tree = sections(old)
    placed = {key for subs in tree.values() for keys in subs.values() for key in keys}
    for key, n in sorted(nodes.items(), key=lambda item: item[1]["title"].lower()):
        if key not in placed:
            path = n["category"].split("/")
            sub = label(path[:2], names) if len(path) > 1 else "General"
            tree.setdefault(label(path[:1], names), {}).setdefault(sub, []).append(key)
    count = Counter(plugin for plugin, _ in nodes)
    total = ", ".join(f"`{p}` ({c})" for p, c in sorted(count.items()))
    # The text between the first lines and the list of sections is written by hand and kept.
    intro = re.search(r"\n\n(This page is generated .*?)\n\n- \[", old, re.S).group(1)
    body, tops = [], []
    for top, subs in tree.items():
        tables = []
        for sub, keys in subs.items():
            rows = [nodes[k] for k in keys if k in nodes]
            if rows:
                tables += ["", *([f"### {sub}", ""] if sub else []), HEAD]
            for n in rows:
                said = " ".join(n["description"].split()).replace("|", "\\|")
                tables.append(f"| {n['title']} | `{n['ty']}` | {said} |")
        if tables:
            tops.append(top)
            body += ["", f"## {top}", *tables]
    head = [
        "# Nodes",
        "",
        f"Graft ships {len(nodes)} nodes in {len(count)} built-in packs: {total}. `graft.std` and `graft.flow` are written in Rust and run "
        "inside the engine; the others are Python plugins that run in a worker.",
        "",
        intro,
        "",
        *[f"- [{t}](#{anchor(t)})" for t in tops],
    ]
    return "\n".join(head + body) + "\n"


def main(binary: str, check: bool) -> None:
    old = PAGE.read_text(encoding="utf-8")
    new = page(binary, old)
    if check and new != old:
        sys.exit("docs/nodes.md is out of date: run python tools/nodes_page.py <graft binary>")
    if not check:
        PAGE.write_text(new, encoding="utf-8", newline="\n")
        print("wrote docs/nodes.md")


if __name__ == "__main__":
    main(sys.argv[1], "--check" in sys.argv[2:])
