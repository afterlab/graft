"""The sampler flow_renoise (SANA-Video 2.5's base update) on a plain latent: the update written out, the last step on x0, and its refusal
outside flow models."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace as NS

import graft as g
import torch

from graft_core.sampling.samplers import SAMPLERS, find_sampler
from graft_core.sampling.space import FLOW, VE


class FlowRenoise(unittest.TestCase):
    def test_the_update(self):
        gen = torch.Generator().manual_seed(3)
        draws = [torch.randn(2, 3, generator=gen) for _ in range(3)]
        noise = iter(list(draws))
        sigmas = torch.tensor([1.0, 0.7, 0.3, 0.0])
        x = torch.randn(2, 3, generator=gen)
        denoise = lambda x, s: 0.5 * x * (1 - s)  # noqa: E731
        got = find_sampler("flow_renoise")(denoise, x.clone(), sigmas, noise=NS(ancestral=lambda: next(noise)), space=FLOW)
        want, keep = x.clone(), math.sqrt(1 - 0.36)
        for i in range(3):
            s, s1 = sigmas[i], sigmas[i + 1]
            x0 = denoise(want, s)
            if i == 2:
                want = x0
                break
            eps = (want - (1 - s) * x0) / s
            want = (1 - s1) * x0 + s1 * (keep * eps + 0.6 * draws[i])
        torch.testing.assert_close(got, want)

    def test_it_is_offered_and_only_for_flow_models(self):
        self.assertIn("flow_renoise", SAMPLERS)
        with self.assertRaisesRegex(g.UserError, "for flow models"):
            SAMPLERS["flow_renoise"](lambda x, s: x, torch.zeros(1), torch.tensor([1.0, 0.0]), noise=None, space=VE)


if __name__ == "__main__":
    unittest.main()
