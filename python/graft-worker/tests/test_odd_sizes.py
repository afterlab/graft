"""Upscalers and video networks at sizes their network's grid does not divide, on tiny random weights: the result has the whole
picture in it, at the size that was asked for.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
PLUGINS = Path(__file__).parents[2] / "plugins"
sys.path[:0] = [str(PLUGINS / p / d) for p in ("graft-core-nodes", "graft-restore") for d in ("src", "dev")]

import graft as g
import torch

from graft_core.families.wan import adapter
from graft_core.families.wan.fun import network as fun
from graft_core.families.wan.humo import network as humo
from graft_core.families.wan.network import WanModel
from graft_core.families.wan.vace import patch as vace
from graft_core_dev import check_family
from graft_core_dev.families import wan, wan_mh
from graft_core_dev.tiny import chain
from graft_restore.seedvr2 import pipeline as seedvr2

# Harness, the picture's height and width (and frames), and the scale of each chain that is run.
UPSCALERS = (
    ("seedvr2", (21, 37), {"image": 2, "tiled": 4}),
    ("seedvr2", (24, 27), {"image": 2, "dit7b": 2}),
    ("seedvr2", (33, 32), {"image": 2}),
    ("kandinsky_sr", (21, 37), {"flash": 2, "base": 4}),
    ("relayvsr", (21, 37, 7), {"x4": 4, "x2": 2}),
    ("obssplat", (21, 37, 7), {"x4": 4, "tiled": 4}),
    ("kandinsky_vsr", (47, 83, 7), {"x2": 2}),
)


class Upscalers(unittest.TestCase):
    def test_a_picture_of_any_size_comes_back_whole(self):
        for name, size, chains in UPSCALERS:
            family = check_family._load(check_family.find(name), f"odd_{name}")
            family.H, family.W, *rest = size
            if rest:
                family.F = rest[0]
            with tempfile.TemporaryDirectory() as tmp:
                files = family.write(Path(tmp), 0, check_family.REPO)
                host = chain.host_for(check_family.REPO / family.PLUGIN)
                steps = family.chains(files)
                for which, scale in chains.items():
                    with self.subTest(upscaler=name, size=size, chain=which):
                        out = next(o for k, o in chain.run(host, steps[which]).outputs.items() if k.startswith("up."))
                        self.assertEqual(out.shape, (*(rest or [1]), size[0] * scale, size[1] * scale, 3))
                        self.assertTrue(out.finite)

    def test_seedvr2_repeats_the_last_rows_columns_and_frames(self):
        clip = torch.rand(6, 21, 37, 3)
        x = seedvr2.to_model(clip)
        self.assertEqual(x.shape, (1, 3, 9, 32, 48))
        back = (x[0].permute(1, 2, 3, 0) + 1) / 2
        torch.testing.assert_close(back[:6, :21, :37], clip)
        torch.testing.assert_close(back[7, 31, 47], clip[5, 20, 36])


class WanOddLatent(unittest.TestCase):
    """A latent with an odd side is padded to the 2 x 2 patches and cut back; what lies beside it follows."""

    def call(self, net, x, t, **extras):
        entry = g.CondEntry(cross_attn=torch.rand(1, 5, 64), extras=extras)
        return adapter.WanAdapter(net, torch.device("cpu"), {"dtype": "fp32"})(x, t, [entry])

    def test_the_networks_answer_at_the_latents_own_size(self):
        x = torch.rand(1, 16, 3, 9, 11)
        net = WanModel(wan.tiny_config()).float().eval().requires_grad_(False)
        net.load_state_dict(wan.tiny_weights(0))
        self.assertEqual(self.call(net, x, torch.tensor([0.5])).shape, x.shape)
        self.assertEqual(self.call(net, x, torch.full((1, 3 * 4 * 5), 0.5)).shape, x.shape)  # one time for each token of the even part
        talks = humo.HuMoModel(wan_mh.humo_config()).float().eval().requires_grad_(False)
        talks.load_state_dict(wan_mh.humo_weights(0))
        self.assertEqual(self.call(talks, x, torch.tensor([0.5]), **{humo.REF_KEY: torch.rand(1, 16, 1, 9, 11)}).shape, x.shape)

    def test_what_goes_with_the_latent_is_padded_like_it(self):
        clip = torch.rand(1, 4, 3, 9, 11)
        for fit, more in ((lambda v: vace._fit(v, (1, 4, 3, 10, 12)), "vace"), (lambda v: fun._fit(v, (1, 4, 3, 10, 12), v.device), "fun")):
            with self.subTest(what=more):
                out = fit(clip)
                self.assertEqual(out.shape, (1, 4, 3, 10, 12))
                self.assertTrue(torch.equal(out[..., :9, :11], clip))
                self.assertTrue(torch.equal(out[..., 9, 11], clip[..., 8, 10]))
        picture = torch.rand(1, 4, 9, 11)
        self.assertEqual(fun._fit(picture, (1, 4, 10, 12), picture.device).shape, (1, 4, 10, 12))


if __name__ == "__main__":
    unittest.main()
