"""`python -m graft build-manifest <plugin dir> [--out FILE]`, `python -m graft check <plugin dir>` and
`python -m graft resolve-models <plugin dir>` (the files of declared Hugging Face models, as TOML)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from graft import manifest, manifest_check


EXIT_CODES = {"ok": 0, "problems": 1, "failed": 2}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="graft")
    sub = p.add_subparsers(dest="cmd", required=True)
    build = sub.add_parser("build-manifest", help="write graft-plugin.json")
    build.add_argument("plugin_dir", type=Path)
    build.add_argument("--out", type=Path, help="write here instead of into the plugin directory")
    check = sub.add_parser("check", help="import the plugin and check declarations against the manifest")
    check.add_argument("plugin_dir", type=Path)
    resolve = sub.add_parser("resolve-models", help="print the files (size, sha256) of each declared Hugging Face model, as TOML")
    resolve.add_argument("plugin_dir", type=Path)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.cmd == "resolve-models":
        from graft import model_decl

        print(model_decl.resolve(args.plugin_dir), end="")
        return 0
    try:
        if args.cmd == "build-manifest":
            path, built = manifest.build(args.plugin_dir, args.out)
            print(f"{path}: {built['name']} {built['version']}, {len(built['nodes'])} node(s), manifest_hash {built['manifest_hash'][:12]}")
            return 0
        report = manifest_check.check(args.plugin_dir)
    except manifest.ManifestError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_CODES["failed"]
    except Exception as e:
        if line := manifest.import_failure(e, args.plugin_dir):
            print(f"error: {line}", file=sys.stderr)
            return EXIT_CODES["failed"]
        raise
    for line in report.warnings:
        print(f"warning: {line}", file=sys.stderr)
    for line in report.problems:
        print(f"problem: {line}", file=sys.stderr)
    if not report.problems:
        print("ok")
    return EXIT_CODES["problems" if report.problems else "ok"]


if __name__ == "__main__":
    raise SystemExit(main())
