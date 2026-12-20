"""Tests of the midpoint sampler, with denoisers whose right answer is known. No model and no window.

    PYTHONPATH=src python -m unittest discover -s tests
"""

from __future__ import annotations

import unittest

import torch
from graft_core.toolkit.sampling import FLOW, SAMPLERS

from example_toy.sampler import midpoint


def run(sampler, steps: int, space) -> float:
    """How far the latent is from the right one after `steps` steps, for pictures whose pixels are normally distributed (mean 0, spread 0.5):
    the best estimate and the exact path of the ODE are known for them."""
    spread = 0.5

    def scale(sigma):  # of a noisy pixel
        alpha = 1 - sigma if space is FLOW else 1.0
        return (alpha ** 2 * spread ** 2 + sigma ** 2) ** 0.5

    def denoise(x, sigma):
        alpha = 1 - sigma if space is FLOW else 1.0
        return x * alpha * spread ** 2 / scale(sigma) ** 2

    sigmas = torch.linspace(0.9, 0.1, steps + 1, dtype=torch.float64)
    start = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    right = start * scale(sigmas[-1]) / scale(sigmas[0])
    return float((sampler(denoise, start, sigmas, noise=None, callback=None, space=space) - right).abs().max())


class MidpointTests(unittest.TestCase):
    def test_it_is_at_least_second_order_for_flow_and_other_models(self):
        for space in (None, FLOW):
            with self.subTest(space=getattr(space, "name", "ve")):
                self.assertLess(run(midpoint, 16, space), run(SAMPLERS["euler"], 32, space) / 4)  # with as many model calls
                self.assertGreater(run(midpoint, 16, space) / run(midpoint, 32, space), 3.5)  # half the step, a quarter of the error

    def test_it_ends_on_the_estimate_and_shows_every_step(self):
        seen = []
        out = midpoint(lambda x, s: torch.full_like(x, 0.25), torch.ones(1, 4, 2, 2), torch.tensor([1.0, 0.5, 0.0]), callback=lambda i, x, x0: seen.append(i))
        self.assertTrue(torch.equal(out, torch.full((1, 4, 2, 2), 0.25)))
        self.assertEqual(seen, [0, 1])


if __name__ == "__main__":
    unittest.main()
