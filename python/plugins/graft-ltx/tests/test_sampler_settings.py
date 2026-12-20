"""The Sampler settings an LTX-2.5 file gets (#171): distilled when the name says so (as the loader reads it), else dev."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from graft_core.family import fitting as F

from graft_ltx import family
from graft_ltx.nodes import _variant

MANIFEST = Path(__file__).resolve().parents[1] / "graft-plugin.json"


class Settings(unittest.TestCase):
    def test_the_words_read_a_name_as_the_loader_does(self):
        block = next(a for a in json.loads(MANIFEST.read_text(encoding="utf-8"))["archs"] if a["id"] == "ltx2")["sampling"]
        for name in ["ltx-2.5-distilled-fp8.safetensors", "LTX-2.5-22B-Distilled.gguf", "ltx-2.5-dev.safetensors", "ltx25.safetensors"]:
            with self.subTest(name=name):
                found = F.variant_by_name(block, name)
                self.assertEqual(found["name"] if found else "dev", _variant(name, "auto"))
        v = {x["name"]: (x["steps"], x["cfg"]) for x in block["variants"]}
        self.assertEqual(v, {"distilled": (len(family.DISTILLED_SIGMAS), 1.0), "dev": (family.DEV_STEPS, family.DEV_CFG)})
        self.assertEqual((block["steps"], block["cfg"]), (family.DEV_STEPS, family.DEV_CFG))


if __name__ == "__main__":
    unittest.main()
