"""A plugin imports from Graft only what `import graft` gives and `graft_core.toolkit`. What these list in `__all__` stays the same in every 0.1.x
release; what they list in `PROVISIONAL` may change, and `graft check` names what your plugin uses of that.

This test reads the plugin's own source (nothing of it is run) and fails on an import of `graft_worker`, of `graft_core` outside its
`toolkit`, or of a module of the SDK (`graft.memory`). `graft check` says the same. Copy it into your plugin as it is.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

import graft

SRC = Path(__file__).resolve().parents[1] / "src"


def private_imports(source: str) -> list[str]:
    """The modules of Graft that `source` imports and a plugin must not."""
    modules = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            # `from graft_core import toolkit` imports graft_core.toolkit; `from graft_core import loading` does not.
            named = node.module == "graft_core" or node.module.split(".")[0] == "graft"
            modules += [f"{node.module}.{a.name}" for a in node.names] if named else [node.module]
    return [m for m in modules if is_private(m)]


def is_private(module: str) -> bool:
    top, _, rest = module.partition(".")
    if top == "graft":
        return bool(rest) and rest not in graft.__all__ and rest not in graft.PROVISIONAL
    return top == "graft_worker" or (top == "graft_core" and rest.split(".")[0] != "toolkit")


class OnlyThePublicSurface(unittest.TestCase):
    def test_the_plugin_imports_nothing_private(self):
        for path in sorted(SRC.rglob("*.py")):
            with self.subTest(file=path.relative_to(SRC).as_posix()):
                self.assertEqual(private_imports(path.read_text(encoding="utf-8")), [])

    def test_the_test_sees_a_private_import(self):
        self.assertEqual(private_imports("from graft_worker import loop"), ["graft_worker"])
        self.assertEqual(private_imports("import graft_core.loading.quant"), ["graft_core.loading.quant"])
        self.assertEqual(private_imports("from graft_core import loading"), ["graft_core.loading"])
        self.assertEqual(private_imports("import graft as g\nfrom graft_core import toolkit\nfrom graft_core.toolkit.weights import read_header"), [])


if __name__ == "__main__":
    unittest.main()
