"""The Sampler settings a HunyuanVideo 1.5 file gets (#171): the manifest's variant words read a file name as variant_of does,
and each variant has the release's steps and CFG."""

from __future__ import annotations

import itertools
import json
import unittest
from pathlib import Path

from graft_core.family import fitting as F

from graft_hunyuan_video.config import NAME_WORDS, VARIANTS, variant_of
from graft_hunyuan_video.family import DEFAULT_VARIANT

MANIFEST = Path(__file__).resolve().parents[1] / "graft-plugin.json"


def block() -> dict:
    return next(a for a in json.loads(MANIFEST.read_text(encoding="utf-8"))["archs"] if a["id"] == "hunyuan_video15")["sampling"]


class Settings(unittest.TestCase):
    def test_the_words_read_a_name_as_the_loader_does(self):
        parts = (["480p", "720p", "1080p", ""], ["i2v", "t2v", ""], ["distilled", "cfg_distilled", "step_distilled", "sr_distilled", ""])
        names = ["hunyuanvideo1.5_" + "_".join(p for p in combo if p) + ".safetensors" for combo in itertools.product(*parts)]
        names += ["HunyuanVideo-1.5-720p-I2V-Q8_0.gguf", "hy15_t2v.safetensors", "my_finetune.safetensors"]
        for name in names:
            with self.subTest(name=name):
                found = F.variant_by_name(block(), name)
                # A super-resolution file is known by its shapes: its release names say _sr.
                self.assertEqual(found["name"] if found else DEFAULT_VARIANT, variant_of(name, sr="_sr" in F.name_key(name)))

    def test_each_variant_has_the_release_values(self):
        b = block()
        self.assertEqual((b["steps"], b["cfg"]), (VARIANTS[DEFAULT_VARIANT][3], VARIANTS[DEFAULT_VARIANT][2]))
        self.assertEqual([v["name"] for v in b["variants"]], [name for name, _ in NAME_WORDS])
        for v in b["variants"]:
            self.assertEqual((v["steps"], v["cfg"]), (VARIANTS[v["name"]][3], VARIANTS[v["name"]][2]), v["name"])
        self.assertEqual(set(VARIANTS) - {DEFAULT_VARIANT}, {v["name"] for v in b["variants"]})


if __name__ == "__main__":
    unittest.main()
