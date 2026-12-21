"""The DFR passes on the shared samplers against diffusers' schedulers. A small stand-in for the network, CPU only.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-ltx/tests`."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from graft_ltx import dfr
from graft_ltx.dit.adapter import TIME_SCALE


class Net:
    audio_rope = SimpleNamespace(prepare_audio_coords=lambda b, n, dev: torch.zeros(b, n))

    def __call__(self, *, hidden_states, audio_hidden_states, timestep, audio_timestep, **_):
        video = torch.sin(hidden_states * 1.7 + audio_hidden_states.mean()) + (timestep / TIME_SCALE).unsqueeze(-1)
        return video, torch.cos(audio_hidden_states * 1.3 + hidden_states.mean()) * (1 + audio_timestep.view(-1, 1, 1) / TIME_SCALE)


class TheLoop(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(0)
        draw = lambda *shape: torch.randn(shape, generator=gen)  # noqa: E731
        strength = torch.tensor([0.0, 0.0, 0.95, 1.0])[torch.randint(0, 4, (1, 24, 1), generator=gen)]
        self.canvas = dfr.Canvas(draw(1, 24, 8), strength, draw(1, 24, 8), draw(1, 3, 24, 2), torch.zeros(1, 24, 1), None, (1, 4, 6))
        self.audio, self.context = draw(1, 10, 8), (draw(1, 5, 4), draw(1, 5, 4))

    def run_(self, sigmas, **kw):
        return dfr.denoise(Net(), self.canvas, context=self.context, sigmas=list(sigmas), fps=25.0, audio=self.audio, dtype=torch.float32, **kw)

    def reference(self, sigmas, scheduler, audio_moves: bool, **kw):
        """The release's loop: every token's x0 at its own noise level, the conditioning mixed in, then the scheduler's step."""
        cv, x, audio = self.canvas, self.canvas.x, self.audio
        for i, s in enumerate([float(s) for s in sigmas]):
            time = torch.full((1, 1), s * TIME_SCALE) * (1 - cv.mask.squeeze(-1))
            v, va = Net()(hidden_states=x, audio_hidden_states=audio, timestep=time,
                          audio_timestep=torch.full((1,), s * TIME_SCALE if audio_moves else 0.0))
            x0 = (x - v * (time / TIME_SCALE).unsqueeze(-1)) * (1 - cv.mask) + cv.clean * cv.mask
            x = scheduler.step((x - x0) / s, scheduler.timesteps[i], x, return_dict=False, **kw)[0]
            if kw:
                x = x * (1 - cv.mask) + cv.clean * cv.mask
            if audio_moves:
                audio = audio + (scheduler.sigmas[i + 1] - scheduler.sigmas[i]) * va
        return x, audio

    def test_the_temporal_rounds_take_the_ancestral_step_of_the_release(self):
        from diffusers import LTXEulerAncestralRFScheduler

        scheduler = LTXEulerAncestralRFScheduler(eta=dfr.ETA)
        scheduler.set_timesteps(sigmas=[*dfr.ROUND, 0.0])
        want, _ = self.reference(dfr.ROUND, scheduler, False, generator=torch.Generator().manual_seed(7))
        got, audio = self.run_(dfr.ROUND, freeze_audio=True, eta=dfr.ETA, generator=torch.Generator().manual_seed(7))
        torch.testing.assert_close(got, want, rtol=0, atol=2e-5)
        self.assertIs(audio, self.audio)

    def test_the_first_pass_moves_picture_and_sound(self):
        from diffusers import FlowMatchEulerDiscreteScheduler

        scheduler = FlowMatchEulerDiscreteScheduler()
        scheduler.set_timesteps(sigmas=list(dfr.DISTILLED))
        steps: list[int] = []
        want, want_audio = self.reference(dfr.DISTILLED, scheduler, True)
        got, audio = self.run_(dfr.DISTILLED, step=lambda i, _: steps.append(i), step_offset=2)
        torch.testing.assert_close(got, want, rtol=0, atol=2e-5)
        torch.testing.assert_close(audio, want_audio, rtol=0, atol=2e-5)
        self.assertEqual(steps, [i + 2 for i in range(len(dfr.DISTILLED))])


if __name__ == "__main__":
    unittest.main()
