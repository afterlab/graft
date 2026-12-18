"""Which files the saves that can overwrite may replace: any in the outputs folder, only Graft's own in a chosen one.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parents[2] / "plugins" / "graft-core-nodes" / "src"))

import graft as g
from graft_core.image.save import Written
from graft_core.text.captioning.nodes import save_text


class Saves(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.ctx = SimpleNamespace(
            cache_dir=self.dir, sink=lambda: {"output_dir": str(self.dir / "chosen")}, check_cancelled=lambda: None,
            emit_file=lambda path, mime, meta: path)
        (self.dir / "chosen").mkdir()
        self.image = SimpleNamespace(path=str(self.dir / "a.png"))

    def save(self, folder: str, text: str) -> Path:
        return save_text(self.ctx, text=text, files=[self.image], folder=folder)["files"][0]

    def test_the_outputs_folder_overwrites_any_file(self):
        (self.dir / "a.txt").write_text("other")
        self.assertEqual(self.save("", "new").read_text(), "new\n")

    def test_a_chosen_folder_keeps_files_graft_did_not_write(self):
        theirs = self.dir / "chosen" / "a.txt"
        theirs.write_text("other")
        with self.assertRaises(g.UserError):
            self.save("chosen", "new")
        self.assertEqual(theirs.read_text(), "other")
        theirs.unlink()
        self.save("chosen", "one")
        self.assertEqual(self.save("chosen", "two").read_text(), "two\n")

    def test_a_file_saved_to_the_outputs_folder_is_graft_s_own(self):
        path = self.dir / "b.txt"
        Written(self.ctx, "").add(path)
        path.write_text("mine")
        Written(self.ctx, "chosen").check([path])


if __name__ == "__main__":
    unittest.main()
