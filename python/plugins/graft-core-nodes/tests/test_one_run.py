"""One run for every latent and one CFG formula for every model: a part of a joint latent is sampled as it would be alone."""

from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path
from types import SimpleNamespace

import graft as g
import torch

from graft_core.family.registry import LatentLayout, SamplingDefaults
from graft_core.sampling.cfg import cfg_mix
from graft_core.sampling.joint import ONE_SCHEDULE
from graft_core.sampling.run import Part, Request, Run, initial_noise
from graft_core.sampling.samplers import SAMPLERS
from graft_core.sampling.state import PartState, part_seed

PLUGINS = Path(__file__).resolve().parents[2]
VIDEO, AUDIO = LatentLayout(kind="video", channels=4, temporal=4), LatentLayout(kind="audio", channels=3)
FLOW = SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "shift", "shift": 5.0})
FAMILIES = {arch: SimpleNamespace(layout=lambda _a, layout=layout: layout, sampling=lambda _a: FLOW, title=arch) for arch, layout in
            {"av": LatentLayout(kind="av", channels=4, parts={"video": VIDEO, "audio": AUDIO}), "video": VIDEO, "audio": AUDIO}.items()}
MODEL = g.ModelHandle(key="k", arch="none", descriptor={"arch": "none", "sampling": {"kind": "flow", "shift": {"mode": "shift", "shift": 5.0}}})


class Net:
    """A denoiser that treats every part alike and knows no other."""

    model = None

    def __call__(self, x, sigma):
        return torch.tanh(x * 0.7) * (1.0 - 0.3 * sigma)


def sampled(arch: str, latent: g.LatentValue, req: Request, change=None):
    run = Run(FAMILIES[arch], MODEL, latent, req)
    if change is not None:
        run.main_sigmas = change(run.main_sigmas)
    x = run.start(lambda seed, shape, own: initial_noise(SimpleNamespace(noise=noise), seed, shape, None), "cpu")
    denoise = run.denoiser(Net())
    out = SAMPLERS[req.sampler](denoise, x, run.schedule, noise=run.step_noise(x), space=run.ms.space)
    if isinstance(denoise, Net):
        return run.result(out)
    return run.result(denoise.blend(out, run.schedule[len(run.schedule) - 1]))


def noise(seed, shape, start_index=0):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


class JointAndPlain(unittest.TestCase):
    def setUp(self):
        self.video, self.audio = noise(1, (1, 4, 3, 4, 4)), noise(2, (1, 3, 20))
        self.mask = (torch.arange(4).float()[None, None, :] > 1).float().expand(1, 4, 4) * 0.8

    def both(self, req: Request, mask=None, change=None):
        """The picture alone and in a joint latent, and the sound both ways (its seed is the part's)."""
        joint = g.LatentValue(samples=self.video, arch="none", parts={"video": self.video, "audio": self.audio}, noise_mask=mask)
        out = sampled("av", joint, req, change).parts
        alone = sampled("video", g.LatentValue(samples=self.video, arch="none", noise_mask=mask), req, change).samples
        sound = sampled("audio", g.LatentValue(samples=self.audio, arch="none"), Request(**{**vars(req), "seed": part_seed(req.seed, 1)})).samples
        return (out["video"], alone), (out["audio"], sound)

    def test_each_part_is_sampled_as_it_would_be_alone(self):
        runs = {"plain": {}, "denoise": {"denoise": 0.6}, "slice": {"start_step": 1, "end_step": 4}, "leftover": {"end_step": 3, "return_leftover_noise": True},
                "as it is": {"add_noise": False, "start_step": 2}}
        for sampler in SAMPLERS:
            if sampler in ONE_SCHEDULE:
                continue
            for name, more in runs.items():
                for mask in (None, self.mask):
                    with self.subTest(sampler=sampler, run=name, masked=mask is not None):
                        for got, want in self.both(Request(seed=3, steps=5, cfg=1.0, sampler=sampler, scheduler="simple", **more), mask):
                            self.assertTrue(torch.equal(got, want))

    def test_a_schedule_that_an_extension_lowered_starts_alike(self):
        """A joint latent took the start of the schedule from before the extensions changed it."""
        req = Request(seed=3, steps=3, cfg=1.0, sampler="euler", scheduler="simple", sigmas=[1.0, 0.6, 0.2, 0.0])
        (got, want), _ = self.both(req, change=lambda s: s * 0.8)
        self.assertTrue(torch.equal(got, want))

    def test_a_part_that_is_kept_comes_back_unchanged(self):
        latent = g.LatentValue(samples=self.video, arch="none", parts={"video": self.video, "audio": self.audio},
                               part_masks={"audio": torch.zeros(1, 1, 20)})
        out = sampled("av", latent, Request(seed=3, steps=3, cfg=1.0, sampler="euler", scheduler="simple"))
        self.assertTrue(torch.equal(out.parts["audio"], self.audio))
        self.assertFalse(torch.equal(out.parts["video"], self.video))

    def test_each_gives_every_part_its_own_values(self):
        run = Run(FAMILIES["av"], MODEL, g.LatentValue(samples=self.video, arch="none", parts={"video": self.video, "audio": self.audio}),
                  Request(seed=3, steps=3, cfg=1.0, sampler="euler", scheduler="simple"))
        got = run.each(lambda part, v: (part.shape, v), PartState({"video": 1, "audio": 2}))
        self.assertEqual(got.dict(), {"video": ((1, 4, 3, 4, 4), 1), "audio": ((1, 3, 20), 2)})
        self.assertIsInstance(run.main, Part)


class CfgFormula(unittest.TestCase):
    """The formulas as Graft 0.1.0 had them in the shared sampler, in LTX, SeedVR2, Hunyuan3D, Stable Audio 3, MiniMax Music, ACE-Step and YuE."""

    OLD = {"scale first": (False, lambda c, u, s: u + s * (c - u)), "scale last": (False, lambda c, u, s: u + (c - u) * s),
           "from_cond": (True, lambda c, u, s: c + (c - u) * (s - 1.0)), "from_cond, scale first": (True, lambda c, u, s: c + (s - 1.0) * (c - u))}

    def test_it_is_bit_for_bit_what_the_copies_computed(self):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            cond, uncond = (noise(i, (2, 4, 9, 7)).to(dtype) for i in (1, 2))
            for tenth in range(0, 200):
                s = tenth / 10
                for name, (from_cond, old) in self.OLD.items():
                    self.assertTrue(torch.equal(cfg_mix(cond, uncond, s, from_cond=from_cond), old(cond, uncond, s)), (name, dtype, s))

    def test_a_token_that_is_ruled_out_stays_ruled_out(self):
        logits = noise(1, (2, 6))
        logits[:, 2] = -float("inf")
        got, want = cfg_mix(logits[:1], logits[1:], 2.0), logits[1:] + (logits[:1] - logits[1:]) * 2.0
        self.assertTrue(torch.equal(got, want) or torch.equal(got.isnan(), want.isnan()))

    # What rounds differently from both forms, or mixes more than two predictions; each has the reason beside it.
    OTHER = {"graft-tts/src/graft_tts/chatterbox/models/t3/t3.py"}

    def test_the_formula_is_written_once(self):
        """`a + s (b - a)` and `b + s (b - a)` over a conditional and an unconditional prediction, anywhere in the packs."""
        found = set()
        for path in sorted(PLUGINS.glob("*/src/**/*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add) and isinstance(node.right, ast.BinOp) and isinstance(node.right.op, ast.Mult):
                    start = ast.unparse(node.left)
                    for diff in (node.right.left, node.right.right):
                        if isinstance(diff, ast.BinOp) and isinstance(diff.op, ast.Sub) and start in (ast.unparse(diff.left), ast.unparse(diff.right)):
                            if re.search(r"\b(v_)?(un)?cond|\b(v_)?(unc|neg)|\bguidance", ast.unparse(node).lower()):
                                found.add(path.relative_to(PLUGINS).as_posix())
        self.assertEqual(found, self.OTHER)


if __name__ == "__main__":
    unittest.main()
