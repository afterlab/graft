"""Every name a module uses is defined, and no function takes the name of something the module imports (it would call itself instead).
Read from the files alone: most model code runs only with its weights, so an import or a test on tiny networks does not find these."""

from __future__ import annotations

import ast
import builtins
import symtable
import unittest
from pathlib import Path

PYTHON = Path(__file__).parents[2]
MODULES = sorted(p for folder in PYTHON.glob("**/src") for p in folder.rglob("*.py") if ".venv" not in p.parts)
KNOWN = set(dir(builtins)) | {"__file__", "__path__", "__annotations__"}


def undefined(source: str, name: str) -> list[str]:
    """The global names that functions of a module read and nothing in it makes."""
    top = symtable.symtable(source, name, "exec")
    made = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()} | KNOWN
    found = []

    def declared(table: symtable.SymbolTable) -> None:
        made.update(s.get_name() for s in table.get_symbols() if s.is_declared_global() and s.is_assigned())
        for child in table.get_children():
            declared(child)

    def read(table: symtable.SymbolTable) -> None:
        if table is not top:
            found.extend(f"{table.get_name()}: {s.get_name()}" for s in table.get_symbols()
                         if s.is_global() and s.is_referenced() and s.get_name() not in made)
        for child in table.get_children():
            read(child)

    declared(top)
    read(top)
    return found


def hidden(source: str) -> list[str]:
    """The imports of a module that a function or class below them replaces."""
    imported: set[str] = set()
    found = []
    for x in ast.parse(source).body:
        if isinstance(x, (ast.Import, ast.ImportFrom)):
            imported |= {(a.asname or a.name).split(".")[0] for a in x.names}
        elif isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name in imported:
            found.append(x.name)
    return found


class Names(unittest.TestCase):
    def test_every_name_is_defined_and_no_import_is_hidden(self):
        self.assertGreater(len(MODULES), 500)
        for path in MODULES:
            source = path.read_text(encoding="utf-8")
            with self.subTest(module=path.relative_to(PYTHON).as_posix()):
                self.assertEqual(hidden(source), [])
                if "import *" not in source:
                    self.assertEqual(undefined(source, path.name), [])

    def test_the_check_finds_both(self):
        self.assertEqual(undefined("def f(steps):\n    return float(old_steps)\n", "m"), ["f: old_steps"])
        self.assertEqual(hidden("from a import load\ndef load(d):\n    return load(d['path'])\n"), ["load"])


if __name__ == "__main__":
    unittest.main()
