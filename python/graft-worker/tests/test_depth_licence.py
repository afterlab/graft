"""Depth Anything 3 Large 1.1: its model card and its authors' GitHub table name different licences, and everywhere Graft shows
a licence for it says so.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

REPO = Path(__file__).parents[3]
PACK = REPO / "python" / "plugins" / "graft-control"
BOTH = ("Apache-2.0", "CC BY-NC 4.0")


class DepthLicence(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads((PACK / "graft-plugin.json").read_text(encoding="utf-8"))
        self.models = {m["id"]: m["license"] for m in self.manifest["models"]}

    def says_both(self, text: str, where: str):
        for name in BOTH:
            self.assertIn(name, text, where)

    def test_the_large_model_is_not_shown_as_free_for_commercial_use(self):
        licence = self.models["depth-anything-3-large-1.1"]
        self.assertEqual(licence["terms"], "limits")
        self.assertIn("not settled", licence["plain"])
        self.says_both(licence["plain"], "the sentence beside the download")
        self.says_both(licence["note"], "the consent question")
        self.assertEqual(licence["url"], "https://huggingface.co/depth-anything/DA3-LARGE-1.1")

    def test_the_small_models_stay_free(self):
        self.assertEqual((self.models["depth-anything-v2-small"]["name"], self.models["depth-anything-v2-small"]["terms"]), ("apache-2.0", "free"))

    def test_the_nodes_and_the_docs_say_it(self):
        nodes = [n for n in self.manifest["nodes"] if n["id"] in ("DepthMapDA3", "SolveCamerasDA3")]
        self.assertEqual(len(nodes), 2)
        for node in nodes:
            self.says_both(node["description"], node["id"])
        pages = [PACK / "docs" / "nodes" / "DepthMapDA3.md", PACK / "docs" / "nodes" / "SolveCamerasDA3.md",
                 REPO / "docs" / "families" / "splat-training.md", REPO / "python" / "plugins" / "graft-3d" / "docs" / "splat-training.md"]
        for page in pages:
            self.says_both(page.read_text(encoding="utf-8"), str(page))
        for line in (REPO / "docs" / "models.md").read_text(encoding="utf-8").splitlines():
            if line.startswith(("| Splat training with", "| [H3 Image to Splat]")):
                self.says_both(line, line[:40])


if __name__ == "__main__":
    unittest.main()
