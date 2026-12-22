"""Schedules the release grids need: `uniform` (the shift of evenly spaced times), `sana_video25_fewstep` (saved video sigmas, the audio
part on the main part's clock through `ms.lead`), and Load VAE serving a family's second VAE (`FamilySpec.vaes`). No model file."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace as NS

import graft as g
import torch

from graft_core.components.vae import registry as vae_registry
from graft_core.family.registry import LatentLayout, find_family
from graft_core.sampling import schedulers as S
from graft_core.sampling.model_sampling import FlowSchedule, SamplingSpec
from graft_core.sdxl.nodes import _served


def shift(s: float, t: torch.Tensor) -> torch.Tensor:
    return s * t / (1 + (s - 1) * t)


class Uniform(unittest.TestCase):
    def test_flow_is_the_shift_of_evenly_spaced_times(self):
        for s, steps in ((12.0, 30), (3.0, 30), (1.0, 7)):
            got = S.make_sigmas(FlowSchedule(None, shift=s), "uniform", steps)
            want = shift(s, torch.linspace(1, 0, steps + 1, dtype=torch.float64)).float()
            torch.testing.assert_close(got, want, rtol=0, atol=1e-7)
            self.assertEqual(float(got[0]), 1.0)
            self.assertEqual(float(got[-1]), 0.0)

    def test_discrete_models_take_the_table_at_those_times(self):
        from graft_core.sampling.model_sampling import DiscreteSchedule

        got = S.make_sigmas(DiscreteSchedule(), "uniform", 4)
        self.assertEqual(len(got), 5)
        self.assertEqual(float(got[-1]), 0.0)
        self.assertTrue(bool((got[:-1][1:] < got[:-1][:-1]).all()))

    def test_both_are_offered(self):
        self.assertEqual(S.SCHEDULERS[-2:], ("uniform", "sana_video25_fewstep"))


# The release's FEWSTEP_VIDEO_SIGMAS (sana_video25_sampler.py).
RELEASE = {
    8: (0.9998332262, 0.9765623182, 0.9471688271, 0.9088703563, 0.8568977118, 0.7823363063, 0.6663702130, 0.4612543286),
    4: (0.9998332262, 0.9471688271, 0.8568977118, 0.6663702130),
}


class FewStep(unittest.TestCase):
    def test_the_video_sigmas_at_the_family_shift_are_the_releases(self):
        for steps in (8, 4):
            got = S.make_sigmas(FlowSchedule(None, shift=6.0), "sana_video25_fewstep", steps)
            torch.testing.assert_close(got, torch.tensor((*RELEASE[steps], 0.0)), rtol=0, atol=0)
            self.assertEqual(S.SANA_FEWSTEP_SIGMAS[steps], RELEASE[steps])
        self.assertEqual(len(S.make_sigmas(FlowSchedule(None, shift=6.0), "sana_video25_fewstep", 6)), 7)

    def test_other_counts_are_shift_6_of_the_grid(self):
        t = 0.999 * (1 - torch.arange(6, dtype=torch.float64) / 6)
        torch.testing.assert_close(S.make_sigmas(FlowSchedule(None, shift=6.0), "sana_video25_fewstep", 6)[:-1], shift(6.0, t).float(), rtol=0, atol=2e-7)
        for steps in (8, 4):  # the release's table is that grid to within 1e-7
            t = 0.999 * (1 - torch.arange(steps, dtype=torch.float64) / steps)
            torch.testing.assert_close(torch.tensor(RELEASE[steps], dtype=torch.float64), shift(6.0, t), rtol=0, atol=1e-7)

    def test_a_flow_shift_set_on_the_model_moves_them(self):
        at6 = S.make_sigmas(FlowSchedule(None, shift=6.0), "sana_video25_fewstep", 8)
        at9 = S.make_sigmas(FlowSchedule(None, shift=9.0), "sana_video25_fewstep", 8)
        t = 0.999 * (1 - torch.arange(8, dtype=torch.float64) / 8)
        torch.testing.assert_close(at9[:-1], shift(9.0, t).float(), rtol=0, atol=2e-7)
        self.assertTrue(bool((at9[:-1] > at6[:-1]).all()))

    def test_a_following_part_takes_the_main_parts_clock(self):
        video = SamplingSpec("flow", shift_mode="shift", shift=6.0).build(width=1344, height=768, seq=16 * 24 * 42)
        audio = SamplingSpec("flow", shift_mode="shift", shift=2.0).build(width=0, height=0, seq=200)
        audio.lead = video
        k = S.sana_video_shift(video.seq)
        self.assertAlmostEqual(k, math.exp(math.log(3) + (math.log(22.141101) - math.log(3)) * (16128 - 4290) / (41400 - 4290)), places=9)
        v = torch.tensor((*RELEASE[8], 0.0), dtype=torch.float64)
        want = shift(2.0, v / (k - (k - 1) * v)).float()
        torch.testing.assert_close(S.make_sigmas(audio, "sana_video25_fewstep", 8), want, rtol=0, atol=2e-7)

    def test_the_shift_is_capped(self):
        self.assertAlmostEqual(S.sana_video_shift(10), 3.0, places=12)
        self.assertEqual(S.sana_video_shift(10**6), 18.0)

    def test_a_lead_without_its_token_count_is_refused(self):
        audio = FlowSchedule(None, shift=2.0)
        audio.lead = FlowSchedule(None, shift=6.0)
        with self.assertRaisesRegex(ValueError, "token count"):
            S.make_sigmas(audio, "sana_video25_fewstep", 8)


class SecondVae(unittest.TestCase):
    """Load VAE with the family set: a family's `vaes` serve too, each in its own latent layout."""

    def spec(self) -> NS:
        find_family("h3")  # registers the H3 VAEs
        video = next(e for e in vae_registry.vaes() if e.id.startswith("h3") and e.id != "h3_audio")
        return NS(vae=video.id, vaes=("h3_audio",), title="Test family",
                  layout=lambda arch: LatentLayout(kind="av", channels=24, parts={"video": LatentLayout(kind="video", channels=24),
                                                                                  "audio": LatentLayout(kind="audio", channels=64)})), video

    def test_each_vae_is_served_in_its_own_layout(self):
        spec, video = self.spec()
        audio = vae_registry.vae_for({"vae": "h3_audio"})
        self.assertIs(_served(spec, "test", audio, {"latent_channels": 64}, "x"), audio)
        self.assertIs(_served(spec, "test", video, {"latent_channels": 24}, "x"), video)

    def test_another_file_is_told_what_the_family_takes(self):
        spec, video = self.spec()
        kl = vae_registry.vae_for({})
        with self.assertRaisesRegex(g.UserError, f"x; Test family takes the {video.id} VAE with 24 latent channels or the h3_audio VAE with"):
            _served(spec, "test", kl, {"latent_channels": 4}, "x")

    def test_a_family_with_one_vae_says_it_as_before(self):
        spec, video = self.spec()
        spec.vaes = ()
        with self.assertRaisesRegex(g.UserError, f"^x; Test family takes the {video.id} VAE with 24 latent channels$"):
            _served(spec, "test", vae_registry.vae_for({}), {"latent_channels": 4}, "x")


if __name__ == "__main__":
    unittest.main()
