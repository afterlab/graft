"""Tests of Split tones: each setting gives the outputs that the declaration promises for it."""

from __future__ import annotations

import unittest

import graft as g
import torch

from example_image.tones import split_tones

SPEC = split_tones.__graft_spec__


class SplitTonesTests(unittest.TestCase):
    def test_every_setting_gives_the_outputs_it_declares(self):
        image = g.ImageValue(torch.rand(1, 8, 8, 3))
        for keep in next(p for p in SPEC["inputs"] if p["name"] == "keep")["constraints"]["choices"]:
            with self.subTest(keep=keep):
                declared = [o["name"] for o in SPEC["outputs"] if keep in o["when"]["keep"]]
                self.assertEqual(list(split_tones(None, image=image, keep=keep, split=0.5)), declared)

    def test_the_two_parts_are_the_picture_again(self):
        image = torch.rand(2, 8, 8, 3)
        parts = split_tones(None, image=g.ImageValue(image), keep="both", split=0.4)
        self.assertTrue(torch.equal(parts["shadows"].tensor + parts["highlights"].tensor, image))


if __name__ == "__main__":
    unittest.main()
