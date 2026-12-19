"""What the HunyuanVideo 1.5 nodes keep of a latent, the frame rule of its VAE, joined prompts and prompt schedules. CPU only.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-hunyuan-video/tests`."""

from __future__ import annotations

import logging
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import graft as g
import torch

from graft_core.conditioning.nodes import conditioning_concat
from graft_core.family.latent import frames_to_latents, latents_to_frames
from graft_hunyuan_video import family, nodes, text, vae


def context(**more):
    return SimpleNamespace(log=logging.getLogger("graft.test"), device="cpu", **more)


def latent(**fields) -> g.LatentValue:
    return g.LatentValue(samples=torch.zeros(1, 32, 3, 4, 4), arch="hunyuan_video15", **fields)


class Values(unittest.TestCase):
    def test_the_upsampler_keeps_the_rate_and_the_batch_numbers(self):
        ctx = context(models=SimpleNamespace(use=lambda *_a, **_k: nullcontext()))
        with mock.patch.object(nodes, "_upsampler", return_value=SimpleNamespace(module=None)), mock.patch.object(nodes.sr, "describe", return_value=""), \
                mock.patch.object(nodes.sr, "upsample", lambda _m, x, h, w, _d: torch.ones(*x.shape[:3], h, w)):
            out = nodes.hunyuan_video15_latent_upsample(ctx, latent=latent(fps=30.0, batch_index=[5], noise_mask=torch.ones(1, 1, 3, 4, 4)), upsampler=None,
                                                        width=128, height=128)["latent"]
        self.assertEqual((out.fps, out.batch_index, out.noise_mask, tuple(out.samples.shape)), (30.0, [5], None, (1, 32, 3, 8, 8)))

    def test_the_vae_decodes_the_frames_the_rule_says(self):
        from graft_hunyuan_video_dev.families import hunyuan_video15 as harness

        module = harness._tiny_vae(0).eval()
        for frames in (9, 20):
            cells = frames_to_latents(family.LATENT, frames)
            with torch.inference_mode():
                self.assertEqual(vae.decode(module, torch.zeros(1, 32, cells, 2, 2)).shape[2], latents_to_frames(family.LATENT, cells))

    def test_a_joined_prompt_keeps_the_glyphs_of_both(self):
        def words(length: int, glyphs: int) -> g.ConditioningValue:
            extras = {"glyph": torch.full((1, glyphs, 1472), float(glyphs))} if glyphs else {}
            return g.ConditioningValue(arch="hunyuan_video15", entries=[g.CondEntry(cross_attn=torch.zeros(1, length, 3584), extras=extras)])

        for a, b, want in ((2, 3, 5), (0, 3, 3), (2, 0, 2)):
            entry = conditioning_concat(context(), **{"to": words(4, a), "from": words(5, b)})["conditioning"].entries[0]
            self.assertEqual((entry.cross_attn.shape[1], entry.extras["glyph"].shape[1]), (9, want))

    def test_a_schedule_is_encoded_prompt_by_prompt(self):
        seen = []

        def encode(_ctx, _clip, prompt, _glyph=None):
            seen.append(prompt)
            return g.ConditioningValue(arch="hunyuan_video15", entries=[g.CondEntry(cross_attn=torch.zeros(1, len(prompt), 8), extras={})])

        with mock.patch.object(text, "encode_prompt", encode):
            out = nodes.text_encode_hunyuan_video15(context(), clip=g.ModelHandle(descriptor={}, key="k", arch="hunyuan_video15"), text="a [fox:cats:0.5]")
        self.assertEqual(seen, ["a fox", "a cats"])
        self.assertEqual(out["conditioning"].entries[0].extras["prompt_schedule"]["texts"], {"text": "a [fox:cats:0.5]"})


if __name__ == "__main__":
    unittest.main()
