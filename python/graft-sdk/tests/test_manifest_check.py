"""`graft check`: the list of known architectures and detection sub-types comes from the packs that are installed, so a pack added
to Graft needs no edit here and a plugin using another pack's model filter does not fail.

Run in a worker environment: `python -m unittest discover -s python/graft-sdk/tests`."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from graft import manifest_check


def installed_pack(root: Path, name: str, *, archs=(), subtypes=()) -> str:
    """A pack folder with its written manifest and a src folder, as the packs of the repository are laid out; the src path."""
    (root / "src").mkdir(parents=True)
    manifest = {"name": name, "archs": [{"id": a, "title": a} for a in archs], "model_rules": [{"kind": "text_encoder", "subtype": s} for s in subtypes]}
    (root / "graft-plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    return str(root / "src")


def plugin(arch_filter: str, requires: dict | None = None) -> dict:
    node = {"id": "Load", "inputs": [{"name": "file", "ty": "ModelFile<x>", "widget": {"model": {"arch": arch_filter}}}], "outputs": []}
    return {"archs": [], "nodes": [node], "model_rules": [], **({"requires": requires} if requires else {})}


class Known(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.saved = list(sys.path)
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), self.saved))
        # Only the packs a test installs are known: leave out the ones this environment has.
        sys.path[:] = [p for p in sys.path if not (Path(p or ".").resolve().parent / manifest_check.MANIFEST_FILE).is_file()]

    def install(self, folder: str, name: str, **kw):
        sys.path.append(installed_pack(Path(self.tmp.name) / folder, name, **kw))

    def test_a_subtype_another_installed_pack_declares_is_not_reported(self):
        self.install("core", "graft.core", archs=["sdxl"])
        self.install("flux", "graft.flux2", subtypes=["mistral3_24b"])
        report = manifest_check._check_archs(plugin("mistral3_24b"))
        self.assertEqual((report.problems, report.warnings), ([], []))

    def test_an_unknown_one_is_a_problem_when_core_is_here_and_the_plugin_names_no_requirement(self):
        self.install("core", "graft.core")
        report = manifest_check._check_archs(plugin("nobody_declares_this"))
        self.assertEqual(len(report.problems), 1)
        self.assertIn("nobody_declares_this", report.problems[0])

    def test_with_a_requirement_it_is_only_a_warning(self):
        self.install("core", "graft.core")
        report = manifest_check._check_archs(plugin("nobody_declares_this", requires={"graft.flux2": "^0.1"}))
        self.assertEqual((report.problems, len(report.warnings)), ([], 1))

    def test_an_architecture_of_an_installed_pack_in_a_type_is_known(self):
        self.install("core", "graft.core")
        self.install("music", "graft.music", archs=["stable_audio_3"])
        manifest = plugin("clip_l")
        manifest["nodes"][0]["outputs"] = [{"name": "model", "ty": "Model<stable_audio_3>"}]
        report = manifest_check._check_archs(manifest)
        self.assertEqual((report.problems, report.warnings), ([], []))

    def test_without_core_nothing_is_certain(self):
        self.install("flux", "graft.flux2", subtypes=["mistral3_24b"])
        report = manifest_check._check_archs(plugin("unknown_thing"))
        self.assertEqual((report.problems, len(report.warnings)), ([], 1))


if __name__ == "__main__":
    unittest.main()
