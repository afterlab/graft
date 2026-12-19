"""Color match: every method gives the picture back when the reference has the same colours, and takes on the reference's otherwise.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PLUGINS = Path(__file__).parents[2] / "plugins"
sys.path.insert(0, str(PLUGINS / "graft-core-nodes" / "src"))

import torch

from graft_core.image.color_match import METHODS, match_frame


def photo(seed: int, chroma: float) -> torch.Tensor:
    """`[64, 96, 3]`: strong light and dark with little colour, as most photos have."""
    gen = torch.Generator().manual_seed(seed)
    light = torch.rand(64, 96, 1, generator=gen) * 0.6 + 0.2
    return (light + torch.randn(64, 96, 3, generator=gen) * chroma).clamp(0, 1)


class ColorMatch(unittest.TestCase):
    def test_the_same_colours_change_nothing(self):
        for chroma in (0.0, 0.005, 0.02, 0.1):
            image = photo(1, chroma)
            for method in METHODS:
                with self.subTest(method=method, chroma=chroma):
                    self.assertLess(float((match_frame(image, image, method) - image).abs().max()), 2e-3)

    def test_mkl_takes_the_covariance_of_the_reference(self):
        source, reference = photo(1, 0.02), photo(2, 0.01) * torch.tensor([0.9, 0.8, 0.6]) + 0.05
        out = match_frame(source, reference, "mkl").reshape(-1, 3)
        want = torch.cov(reference.reshape(-1, 3).T)
        self.assertLess(float((torch.cov(out.T) - want).abs().max()), 1e-4)
        self.assertLess(float((out.mean(0) - reference.reshape(-1, 3).mean(0)).abs().max()), 1e-3)

    def test_mkl_of_a_flat_source_stays_finite(self):
        out = match_frame(torch.full((8, 8, 3), 0.5), photo(2, 0.05), "mkl")
        self.assertTrue(bool(torch.isfinite(out).all()))


if __name__ == "__main__":
    unittest.main()
