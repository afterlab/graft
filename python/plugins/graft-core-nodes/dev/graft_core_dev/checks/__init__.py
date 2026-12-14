"""Cross-family checks: `check_family` runs every `checks/*.py` of every plugin's dev folder once per family. A check
file defines `run(family, ctx) -> list[str]` (problems; empty = pass); `ctx` holds the written files, the chain runs
and the plugin folder. Each file is owned by the package that adds it.
"""
