"""What every pack and sample plugin of this repository must state and carry, read from the files alone (no imports of the packs):
the licence, a written manifest that says the same, a help page for every node, and sample plugins that still work when copied out
of the checkout.

Run in a worker environment: `python -m unittest discover -s python/graft-sdk/tests`."""

from __future__ import annotations

import json
import shutil
import tempfile
import tomllib
import unittest
from pathlib import Path

REPO = Path(__file__).parents[3]
PACKS = sorted(p for p in (REPO / "python" / "plugins").iterdir() if (p / "pyproject.toml").is_file())
SAMPLES = sorted(p for p in (REPO / "examples" / "plugins").iterdir() if (p / "pyproject.toml").is_file())
LICENCE = "Apache-2.0"
# A pack whose own code is under another licence, with the reason. None: the ported code of every pack is under a permissive licence
# whose notice is kept next to it (SOURCE.md, LICENSE-*, NOTICE) and Graft's own code is Apache-2.0.
OTHER_LICENCE: dict[str, str] = {}


def pyproject(folder: Path) -> dict:
    return tomllib.loads((folder / "pyproject.toml").read_text(encoding="utf-8"))


class Packs(unittest.TestCase):
    def test_the_fourteen_packs_and_the_two_samples_are_all_here(self):
        self.assertGreaterEqual(len(PACKS), 14)
        self.assertGreaterEqual(len(SAMPLES), 2)

    def test_every_pack_states_its_licence_in_pyproject_and_manifest(self):
        for folder in PACKS + SAMPLES:
            with self.subTest(pack=folder.name):
                project = pyproject(folder)
                want = OTHER_LICENCE.get(folder.name, LICENCE)
                self.assertEqual(project["project"].get("license"), want)
                self.assertEqual(project["tool"]["graft"].get("license"), want)
                written = json.loads((folder / "graft-plugin.json").read_text(encoding="utf-8"))
                self.assertEqual(written["license"], want)

    def test_notices_of_ported_code_are_kept_with_the_pack(self):
        # A pack that bundles ported code names where its notice is: a LICENSE-*, NOTICE or SOURCE.md inside the pack.
        for name in ("graft-mmaudio", "graft-stems", "graft-tts", "graft-utils", "graft-detect"):
            folder = REPO / "python" / "plugins" / name
            with self.subTest(pack=name):
                notices = [p for p in folder.rglob("*") if p.is_file() and (p.name.startswith(("LICENSE", "NOTICE")) or p.name == "SOURCE.md")]
                self.assertTrue(notices, f"{name} has no licence notice")

    def test_a_pack_imports_only_the_sdk_and_the_toolkit_of_core(self):
        import ast

        from graft import manifest_check

        for folder in PACKS:
            written = json.loads((folder / "graft-plugin.json").read_text(encoding="utf-8"))
            own = manifest_check._packages(written)
            for package in sorted(own):
                for path in sorted((folder / "src" / package).rglob("*.py")):
                    with self.subTest(file=path.relative_to(REPO).as_posix()):
                        found = [f"{line} {module}" for line, module in manifest_check._imports_of(ast.parse(path.read_text(encoding="utf-8")))
                                 if module.partition(".")[0] not in own and not manifest_check._is_public_import(module, graft_pack=True)]
                        self.assertEqual(found, [])

    def test_every_python_node_has_a_help_page(self):
        for folder in PACKS:
            written = json.loads((folder / "graft-plugin.json").read_text(encoding="utf-8"))
            for node in written["nodes"]:
                with self.subTest(node=f"{written['name']}/{node['id']}"):
                    self.assertTrue((folder / "docs" / "nodes" / f"{node['id']}.md").is_file())


class Samples(unittest.TestCase):
    def test_a_sample_lists_no_path_into_the_checkout(self):
        for folder in SAMPLES:
            with self.subTest(sample=folder.name):
                project = pyproject(folder)
                self.assertNotIn("graft-sdk", " ".join(project["project"]["dependencies"]))
                for name, source in project.get("tool", {}).get("uv", {}).get("sources", {}).items():
                    for entry in source if isinstance(source, list) else [source]:
                        self.assertNotIn("path", entry, f"{name} is installed from a path that only exists in the checkout")
                lock = (folder / "uv.lock").read_text(encoding="utf-8")
                self.assertNotIn("graft-sdk", lock)
                self.assertNotIn('"../', lock)

    def test_a_sample_copied_out_of_the_checkout_still_checks(self):
        from graft import manifest_check

        for folder in SAMPLES:
            with self.subTest(sample=folder.name), tempfile.TemporaryDirectory() as tmp:
                copy = Path(tmp) / folder.name
                shutil.copytree(folder, copy, ignore=shutil.ignore_patterns("__pycache__"))
                report = manifest_check.check(copy)
                self.assertEqual(report.problems, [])


if __name__ == "__main__":
    unittest.main()
