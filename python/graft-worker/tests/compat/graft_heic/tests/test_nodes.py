"""Tests for the HEIC loader, those that need no pillow-heif and no sample photo. Run from the repository root with the plugin's Python environment:

    python -m unittest discover -s tests
"""

from __future__ import annotations

import json
import logging
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image  # noqa: E402

from graft_heic import nodes  # noqa: E402

CTX = SimpleNamespace(log=logging.getLogger("test"))
FILE = SimpleNamespace(path="picture.heic")


def mask_of(out) -> list:
    return out["mask"].tensor[0].tolist()


class LoadHeic(unittest.TestCase):
    def test_mask_is_the_alpha_like_load_image(self):
        # The left half is opaque, the right half transparent.
        picture = Image.new("RGBA", (4, 2), (200, 100, 50, 255))
        picture.paste((200, 100, 50, 0), (2, 0, 4, 2))
        with mock.patch.object(nodes, "open_heic", lambda path: picture.copy()):
            self.assertEqual(mask_of(nodes.load_image_heic(CTX, file=FILE)), [[1, 1, 0, 0]] * 2)
            self.assertEqual(mask_of(nodes.load_image_heic(CTX, file=FILE, mask_from="selection")), [[0, 0, 1, 1]] * 2)

    def test_mask_without_alpha(self):
        with mock.patch.object(nodes, "open_heic", lambda path: Image.new("RGB", (4, 2))):
            self.assertEqual(mask_of(nodes.load_image_heic(CTX, file=FILE)), [[1, 1, 1, 1]] * 2)
            self.assertEqual(mask_of(nodes.load_image_heic(CTX, file=FILE, mask_from="selection")), [[0, 0, 0, 0]] * 2)

    def test_graphs_of_version_1_keep_the_selection(self):
        spec = next(n for n in json.loads((ROOT / "graft-plugin.json").read_text(encoding="utf-8"))["nodes"] if n["id"] == "LoadImageHEIC")
        self.assertEqual(spec["version"], "2.0")
        self.assertEqual(spec["migrations"], [{"from": 1, "ops": [{"op": "add_input", "name": "mask_from", "value": "selection"}]}])


if __name__ == "__main__":
    unittest.main()
