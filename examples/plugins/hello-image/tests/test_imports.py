"""A plugin imports only `graft` and `graft_core.toolkit` from Graft: that is what stays the same in every 0.1.x release.

This test reads the plugin's own source (nothing is imported or run) and fails on an import of `graft_worker`, or of
`graft_core` outside its `toolkit`. Copy it into your plugin as it is.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"


def private_imports(source: str) -> list[str]:
    """The modules of Graft that `source` imports and a plugin must not."""
    modules = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            # `from graft_core import toolkit` imports graft_core.toolkit; `from graft_core import loading` does not.
            modules += [f"{node.module}.{a.name}" for a in node.names] if node.module == "graft_core" else [node.module]
    allowed = ("graft_core.toolkit",)
    return [m for m in modules
            if m.split(".")[0] == "graft_worker"
            or (m.split(".")[0] == "graft_core" and not any(m == a or m.startswith(a + ".") for a in allowed))]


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
