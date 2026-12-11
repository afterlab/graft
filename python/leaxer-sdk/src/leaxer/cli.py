"""`python -m leaxer build-manifest <plugin dir>` and `python -m leaxer check <plugin dir>`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from leaxer import manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="leaxer")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("build-manifest", "check"):
        sp = sub.add_parser(name)
        sp.add_argument("plugin_dir", type=Path)
    args = p.parse_args(argv)
    if args.cmd == "build-manifest":
        print(manifest.build(args.plugin_dir))
        return 0
    problems = manifest.check(args.plugin_dir)
    for line in problems:
        print(line, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
