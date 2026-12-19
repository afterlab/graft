"""Tiled upscale without a model: what every pass gives the sampler, and what it pastes back.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import logging
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

PLUGINS = Path(__file__).parents[2] / "plugins"
sys.path.insert(0, str(PLUGINS / "graft-core-nodes" / "src"))

import torch

from graft_core.tiled import run
from graft_core.tiled.grid import SEAM_MODES, Rect, build_passes


class Codec:
    """A VAE that keeps the pixels: the sampler below sees and returns them as they are."""

    def __init__(self, *_args, **_kw):
        pass

    active = staticmethod(nullcontext)

    @staticmethod
    def encode(x):
        return x

    decode = encode


def upscale(mode: str, sampler, size=(768, 768), tile=512, masks=None, **kw):
    """`tiled_upscale` of a grey picture with `sampler(pixels, region)` in place of the model; returns (picture, regions)."""
    regions = []

    def sample(_ctx, *, latent, region, **_kw):
        regions.append(region)
        if masks is not None:
            masks.append(latent.noise_mask)
        return SimpleNamespace(samples=sampler(latent.samples, region))

    settings = dict(upscale_by=2.0, tile_width=tile, tile_height=tile, tile_padding=32, mask_blur=8, seam_fix=mode, seam_fix_denoise=0.35,
                    seam_fix_width=64, seam_fix_padding=32, seed=1, steps=1, cfg=1.0, sampler="euler", scheduler="normal", denoise=0.3)
    ctx = SimpleNamespace(log=logging.getLogger("test"), progress=lambda *a: None, check_cancelled=lambda: None, preview=lambda v: None)
    model = SimpleNamespace(arch="sd15")
    with mock.patch.multiple(run, TileCodec=Codec, sample=sample, use_model=lambda *_: nullcontext(), pixel_multiple=lambda _arch: 8):
        out = run.tiled_upscale(ctx, image=torch.full((1, size[1], size[0], 3), 0.5), model=model, positive=None, negative=None, vae=None,
                                upscale_model=None, tiled_decode=False, s=run.Settings(**{**settings, **kw}))
    return out[0], regions


def white(calls: range):
    """A sampler whose `calls` (counted from 0) give white; the others return the picture."""
    count = iter(range(1000))
    return lambda x, _region: torch.ones_like(x) if next(count) in calls else x


class SeamPasses(unittest.TestCase):
    def test_the_sampler_never_gets_a_strip(self):
        """A 64 px band with 32 px of context is a 128 px wide picture: no model draws that, it returns patches of colour."""
        for mode in SEAM_MODES:
            for size in ((768, 768), (768, 300), (700, 900)):
                with self.subTest(mode=mode, size=size):
                    width, height = size[0] * 2, size[1] * 2
                    tiles = build_passes(width, height, 512, 512, "none", 64)[0].rects
                    least = max(r.w for r in tiles), max(r.h for r in tiles)
                    _, regions = upscale(mode, lambda x, _r: x, size)
                    self.assertGreaterEqual(min(r.width for r in regions), min(least[0], width))
                    self.assertGreaterEqual(min(r.height for r in regions), min(least[1], height))
                    for r in regions:
                        self.assertTrue(r.x >= 0 and r.y >= 0 and r.x + r.width <= width and r.y + r.height <= height)

    def test_a_band_changes_only_the_strip_along_the_seam(self):
        out, _ = upscale("band", white(range(9, 99)))  # 1536 px in 9 tiles of 512, then the bands
        changed = (out[..., 0] - 0.5).abs() > 1e-4
        near = torch.zeros(1536, dtype=torch.bool)
        for seam in (512, 1024):
            near[seam - 32 : seam + 32] = True
            self.assertTrue(bool((out[600:900, seam - 1 : seam + 1, 0] > 0.98).all()))
            self.assertTrue(bool((out[seam - 1 : seam + 1, 600:900, 0] > 0.98).all()))
        self.assertFalse(bool((changed & ~(near[None, :] | near[:, None])).any()))

    def test_a_seam_pass_leaves_no_edge_of_its_own(self):
        """White pasted on grey by the column passes alone: the step between two pixels stays that of a ramp to the rectangle's ends."""
        for mode, half in (("band", 32), ("half_tile", 256)):
            with self.subTest(mode=mode):
                out, _ = upscale(mode, white(range(9, 15)))
                row = out[700, :, 0]
                self.assertGreater(float(row.max()), 0.98)
                self.assertLess(float((row[1:] - row[:-1]).abs().max()), 1.2 * 0.5 / half)

    def test_a_band_keeps_its_surroundings(self):
        """The sampler may redraw the strip and its padding; the rest of the crop is held, so the strip takes its colours."""
        masks = []
        upscale("band", lambda x, _region: x, masks=masks)
        self.assertEqual([m is None for m in masks], [True] * 9 + [False] * 12)
        first = masks[9][0, 0]  # the column seam at 512 in the first row: 64 px, 32 of padding on both sides
        self.assertEqual(first.sum(0).bool().sum().item(), 128)
        self.assertTrue(bool(first[:, 192:320].all()))

    def test_at_least_stays_inside_the_image(self):
        self.assertEqual(Rect(448, 0, 128, 544).at_least(512, 512, 1536, 1536), Rect(256, 0, 512, 544))
        self.assertEqual(Rect(0, 0, 100, 100).at_least(512, 512, 1536, 1536), Rect(0, 0, 512, 512))
        self.assertEqual(Rect(1436, 10, 100, 100).at_least(512, 64, 1536, 1536), Rect(1024, 10, 512, 100))
        self.assertEqual(Rect(40, 40, 20, 20).at_least(512, 512, 300, 1536), Rect(0, 0, 300, 512))


if __name__ == "__main__":
    unittest.main()
