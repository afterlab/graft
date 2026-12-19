"""ACE Flash's noise and solvers without weights: the same seed gives the same noise anywhere, and a model that predicts the exact flow
is integrated back to its target by every sampler with exactly the number of forwards it was given.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-music/tests`."""

from __future__ import annotations

import unittest

import torch

from graft_music.ace_flash import dit


class Noise(unittest.TestCase):
    def test_a_seed_gives_the_same_noise_and_a_neighbouring_seed_another(self):
        a, b, c = dit.seeded_noise(8, 5), dit.seeded_noise(8, 5), dit.seeded_noise(8, 6)
        self.assertEqual(tuple(a.shape), (8, dit.LATENT_DIM))
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, c))

    def test_the_noise_is_standard_normal_and_a_long_seed_works(self):
        x = dit.seeded_noise(64, 2**40 + 3)
        self.assertTrue(bool(torch.isfinite(x).all()))
        self.assertAlmostEqual(float(x.mean()), 0.0, delta=0.1)
        self.assertAlmostEqual(float(x.std()), 1.0, delta=0.1)


class Times(unittest.TestCase):
    def test_the_times_fall_from_one_to_zero_and_a_shift_bends_them_toward_the_noise(self):
        plain, shifted = dit.euler_times(4, 1.0), dit.euler_times(4, 3.0)
        self.assertEqual(len(plain), 5)
        self.assertAlmostEqual(float(plain[0]), 1.0)
        self.assertAlmostEqual(float(plain[-1]), 0.0)
        self.assertTrue(bool((plain[:-1] > plain[1:]).all()))
        self.assertTrue(bool((shifted[1:-1] > plain[1:-1]).all()))

    def test_no_steps_is_refused(self):
        with self.assertRaisesRegex(ValueError, "at least 1"):
            dit.euler_times(0, 1.0)

    def test_the_number_of_forwards_of_each_sampler(self):
        self.assertEqual([dit.evaluations(s, 4) for s in ("euler", "midpoint", "ab3")], [4, 8, 5])


class Sampling(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(0)
        self.noise, self.target = torch.randn(6, 4, generator=gen), torch.randn(6, 4, generator=gen)
        self.calls = 0

    def perfect(self, x0, eps, t):
        self.calls += 1
        return self.noise - self.target

    def test_a_model_that_predicts_the_exact_flow_ends_at_its_target_with_the_forwards_it_was_given(self):
        for sampler, nfe in (("euler", 4), ("midpoint", 4), ("ab3", 4)):
            with self.subTest(sampler=sampler):
                self.calls = 0
                out = dit.flow_sample(sampler, self.perfect, self.noise, nfe, shift=3.0)
                self.assertLess(float((out - self.target).abs().max()), 1e-5)
                self.assertEqual(self.calls, nfe)

    def test_what_a_sampler_cannot_do_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown sampler"):
            dit.flow_sample("rk4", self.perfect, self.noise, 4, 1.0)
        with self.assertRaisesRegex(ValueError, "even number"):
            dit.flow_sample("midpoint", self.perfect, self.noise, 3, 1.0)
        with self.assertRaisesRegex(ValueError, "at least two"):
            dit.flow_sample("ab3", self.perfect, self.noise, 1, 1.0)


if __name__ == "__main__":
    unittest.main()
