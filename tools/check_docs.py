"""Checks the Markdown of the repository: every relative link and anchor resolves, and every quoted example is in its file.

    python tools/check_docs.py

Looks at README.md, CHANGELOG.md, docs/**/*.md and examples/**/*.md (not docs/nodes.md, which is generated). Takes well under a second; needs only Python.

- A link `[text](path#anchor)`, a reference definition `[name]: path` or an `<img src>` / `<a href>` to a relative path must name a
  file or folder that exists; an `#anchor` into a Markdown file must be a heading of it (spelled as GitHub does).
- A code block that follows the comment `<!-- from path/to/file -->` must be a piece of that file: line for line, as written
  (the block may be indented, or a piece of a longer indented body; a line that holds only `...` stands for any lines left out). That keeps what the guides show
  from drifting away from the sample plugins, which have tests.
Links to other sites are not followed.
"""

from __future__ import annotations

import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
LINK = re.compile(r"(?<!\!)\[(?:[^\]\[]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)|!\[[^\]]*\]\(\s*<?([^)\s>]+)>?[^)]*\)")
REFDEF = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*<?(\S+?)>?(?:\s+.*)?$")
HTML = re.compile(r"<(?:img|a)\b[^>]*?\b(?:src|href)=\"([^\"]+)\"", re.I)
FROM = re.compile(r"^\s*<!--\s*from\s+(\S+)\s*-->\s*$")
HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$")


def markdown_files() -> list[Path]:
    found = [ROOT / "README.md", ROOT / "CHANGELOG.md"]
    for folder in ("docs", "examples"):
        found += sorted((ROOT / folder).rglob("*.md"))
    # docs/nodes.md is written from the nodes' descriptions: text like `[word](/phonemes/)` in them is markup of a node, not a link.
    return [p for p in found if p.is_file() and p != ROOT / "docs" / "nodes.md"]


def lines_outside_code(text: str) -> list[tuple[int, str]]:
    """(line number, line) for the lines that are not inside a fenced block."""
    out, fence = [], ""
    for number, line in enumerate(text.splitlines(), 1):
        m = FENCE.match(line)
        if m:
            if not fence:
                fence = m.group(1)[0]
            elif m.group(1)[0] == fence:
                fence = ""
            continue
        if not fence:
            out.append((number, line))
    return out


def slug(heading: str) -> str:
    """GitHub's anchor of a heading: marks and tags gone, lower case, spaces to hyphens, other punctuation dropped."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    text = re.sub(r"<[^>]+>", "", text).replace("`", "")
    text = text.strip().lower()
    return re.sub(r"[^\w\- ]", "", text, flags=re.UNICODE).replace(" ", "-")


_ANCHORS: dict[Path, set[str]] = {}


def anchors(path: Path) -> set[str]:
    if path not in _ANCHORS:
        seen: dict[str, int] = {}
        found: set[str] = set()
        for _, line in lines_outside_code(path.read_text(encoding="utf-8")):
            m = HEADING.match(line)
            if m:
                base = slug(m.group(2))
                n = seen.get(base, 0)
                seen[base] = n + 1
                found.add(base if n == 0 else f"{base}-{n}")
            found.update(a.lower() for a in re.findall(r'<a\s+(?:name|id)="([^"]+)"', line))
        _ANCHORS[path] = found
    return _ANCHORS[path]


def targets(text: str) -> list[tuple[int, str]]:
    out = []
    for number, line in lines_outside_code(text):
        line = re.sub(r"`[^`]*`", "", line)
        for m in LINK.finditer(line):
            out.append((number, m.group(1) or m.group(2)))
        m = REFDEF.match(line)
        if m:
            out.append((number, m.group(1)))
        out += [(number, t) for t in HTML.findall(line)]
    return out


def check_links(path: Path) -> list[str]:
    problems = []
    for number, target in targets(path.read_text(encoding="utf-8")):
        if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I) or target.startswith("//"):
            continue
        name, _, anchor = target.partition("#")
        name = name.partition("?")[0]
        where = f"{path.relative_to(ROOT).as_posix()}:{number}"
        file = path if not name else (path.parent / name.replace("%20", " ")).resolve()
        if not file.exists():
            problems.append(f"{where}: {target} does not exist")
        elif anchor and file.suffix == ".md" and anchor.lower() not in anchors(file):
            problems.append(f"{where}: {target} has no heading {anchor!r} in {file.relative_to(ROOT).as_posix()}")
    return problems


def check_excerpts(path: Path) -> list[str]:
    problems, lines = [], path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        m = FROM.match(line)
        if not m:
            continue
        where = f"{path.relative_to(ROOT).as_posix()}:{i + 1}"
        source = ROOT / m.group(1)
        if not source.is_file():
            problems.append(f"{where}: {m.group(1)} does not exist")
            continue
        start = next((j for j in range(i + 1, min(i + 3, len(lines))) if FENCE.match(lines[j])), None)
        if start is None:
            problems.append(f"{where}: no code block follows the comment")
            continue
        end = next((j for j in range(start + 1, len(lines)) if FENCE.match(lines[j])), len(lines))
        block = textwrap.dedent("\n".join(lines[start + 1:end])).splitlines()
        pieces, current = [], []
        for b in block + ["..."]:
            if b.strip() == "...":
                if current:
                    pieces.append(current)
                current = []
            else:
                current.append(b.rstrip())
        text = [x.rstrip() for x in source.read_text(encoding="utf-8").splitlines()]
        for piece in pieces:
            want = textwrap.dedent("\n".join(piece)).splitlines()
            if not any(textwrap.dedent("\n".join(text[k:k + len(piece)])).splitlines() == want for k in range(len(text) - len(piece) + 1)):
                problems.append(f"{where}: this is not in {m.group(1)}, line for line: {piece[0].strip()!r}")
    return problems


def main() -> int:
    problems = []
    for path in markdown_files():
        problems += check_links(path) + check_excerpts(path)
    for p in problems:
        print(p, file=sys.stderr)
    if not problems:
        print(f"ok: {len(markdown_files())} Markdown files")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
