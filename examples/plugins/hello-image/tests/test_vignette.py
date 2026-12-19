"""Tests of the Vignette node, without Graft's window and without a GPU.

Run them in the plugin's environment, from the plugin folder:

    PYTHONPATH=src python -m unittest discover -s tests

A node is a plain function (`@g.node` only records what it declares), so a test calls it with the context it needs.
"""

from __future__ import annotations

import logging
import unittest

import graft as g
import torch

from example_image.nodes import vignette


class Ctx:
    """The part of the context that Vignette uses: a logger."""

    log = logging.getLogger("test")


def run(image: torch.Tensor, **inputs) -> torch.Tensor:
    inputs = {"strength": 1.0, "radius": 0.5, "color": "#000000", **inputs}
    return vignette(Ctx(), image=g.ImageValue(image), **inputs)["image"].tensor


class VignetteTests(unittest.TestCase):
    def test_the_centre_stays_and_the_corners_go_dark(self):
        out = run(torch.ones(1, 64, 64, 3))
        self.assertTrue(torch.allclose(out[0, 32, 32], torch.ones(3)))
        self.assertLess(out[0, 0, 0].max().item(), 0.05)

    def test_every_item_of_a_batch_is_treated_the_same(self):
        out = run(torch.ones(3, 16, 16, 3))
        self.assertEqual(out.shape, (3, 16, 16, 3))
        self.assertTrue(torch.equal(out[0], out[2]))

    def test_strength_zero_changes_nothing(self):
        image = torch.rand(1, 8, 8, 3)
        self.assertTrue(torch.equal(run(image, strength=0.0), image))

    def test_a_colour_that_is_not_hex_is_the_users_mistake(self):
        with self.assertRaises(g.UserError):
            run(torch.ones(1, 8, 8, 3), color="red")


if __name__ == "__main__":
    unittest.main()
