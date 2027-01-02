"""The tiled decodes of the LTX video VAE keep one tile on the card: finished tiles are blended in the computer's memory."""

from __future__ import annotations

import unittest

import torch
from graft_core_dev.tiny.fake_cuda import CARD, FakeCuda, tensors_in
from torch.multiprocessing.reductions import StorageWeakRef
from torch.overrides import TorchFunctionMode

from graft_ltx.vae import diffusion, tiling

CONFIG = {"stage_channels": [128, 64, 32, 32, 32], "stage_depths": [2, 1, 1, 1, 2], "head_dim": 16, "patch_size": 4, "in_channels": 8,
          "stage_kernels": [[3, 3, 3]] * 4, "stage5_kernel": [5, 5, 5], "timestep_scale_multiplier": 1000.0, "t_emb_dim": 32,
          "upsamples": [[[1, 2, 2], 2], [[2, 1, 1], 2], [[2, 2, 2], 1], [[2, 2, 2], 1]]}


class Peak(TorchFunctionMode):
    """The most bytes the card held at once in tensors made since this began."""

    def __init__(self, card: FakeCuda):
        super().__init__()
        self.card, self.live, self.most = card, {}, 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tensors_in(out):
            if self.card.holds(t):
                s = t.untyped_storage()
                if s._cdata not in self.live:
                    self.live = {k: v for k, v in self.live.items() if not v[0].expired()}
                    self.live[s._cdata] = (StorageWeakRef(s), s.nbytes())
                    self.most = max(self.most, sum(n for _ref, n in self.live.values()))
        return out


def pixels(z: torch.Tensor) -> torch.Tensor:
    """A decoder of 32 x 32 pixels a latent whose tiles differ where they overlap, as those of a network do."""
    x = z[:, :3].repeat_interleave(32, dim=3).repeat_interleave(32, dim=4)
    x *= torch.linspace(0.5, 1.5, x.shape[3], device=z.device, dtype=z.dtype).view(-1, 1)
    x *= torch.linspace(1.5, 0.5, x.shape[4], device=z.device, dtype=z.dtype)
    return x


def all_then_blend(tiles: list[list[torch.Tensor]], keep: tuple[int, int], over: tuple[int, int]) -> torch.Tensor:
    """Every tile first, then the seams in their order: how it was."""
    out = []
    for i, row in enumerate(tiles):
        cols = []
        for j, t in enumerate(row):
            if i > 0:
                t = tiling.blend(tiles[i - 1][j], t, over[0], 3)
            if j > 0:
                t = tiling.blend(row[j - 1], t, over[1], 4)
            cols.append(t[:, :, :, : keep[0] if i < len(tiles) - 1 else None, : keep[1] if j < len(row) - 1 else None])
        out.append(torch.cat(cols, dim=4))
    return torch.cat(out, dim=3)


class Spatial(unittest.TestCase):
    def test_the_picture_is_the_one_of_blending_all_tiles_together(self):
        for dtype in (torch.float32, torch.bfloat16):
            for h, w in ((7, 9), (4, 11), (12, 5), (3, 3)):
                with self.subTest(dtype=dtype, size=(h, w)):
                    z = torch.randn(1, 4, 2, h, w, generator=torch.Generator().manual_seed(h)).to(dtype)
                    got = tiling.spatial(pixels, z, tile=128, overlap=32, encode=False)
                    if max(h, w) <= 4:
                        want = pixels(z)
                    else:
                        tiles = [[pixels(z[:, :, :, i : i + 4, j : j + 4]) for j in range(0, w, 3)] for i in range(0, h, 3)]
                        want = all_then_blend(tiles, (96, 96), (32, 32))
                    self.assertEqual(got.shape, (1, 3, 2, h * 32, w * 32))
                    self.assertTrue(torch.equal(got, want))

    def test_the_card_holds_one_tile(self):
        z = torch.randn(1, 4, 2, 13, 13)
        with FakeCuda() as card:
            on_card = z.to(CARD)
            with Peak(card) as alone:
                del_me = pixels(on_card[:, :, :, :4, :4])
            tile = del_me.numel() * 4
            del del_me
            with Peak(card) as peak:
                out = tiling.spatial(pixels, on_card, tile=128, overlap=32, encode=False)
            where = out.device.type
        self.assertGreater(out.numel() * 4, 8 * tile)
        self.assertLessEqual(peak.most, alone.most + tile // 4)  # the seam at most
        self.assertEqual(where, "cpu")

    def test_an_encode_gives_its_latents_on_the_card(self):
        def shrink(x: torch.Tensor) -> torch.Tensor:
            return x[:, :, :, ::32, ::32].clone()

        with FakeCuda():
            x = torch.randn(1, 3, 1, 256, 320).to(CARD)
            out = tiling.spatial(shrink, x, tile=128, overlap=32, encode=True)
            self.assertEqual((out.device, tuple(out.shape)), (CARD, (1, 3, 1, 8, 10)))

    def test_it_can_be_stopped_after_each_tile(self):
        seen = []
        tiling.spatial(pixels, torch.zeros(1, 4, 1, 7, 4), tile=128, overlap=32, encode=False, check=lambda: seen.append(1))
        self.assertEqual(len(seen), 3 * 2)


class Diffusion(unittest.TestCase):
    TILES = {"tile": (16, 64, 64), "stride": (8, 32, 32)}

    def decoder(self) -> diffusion.DiffusionDecoder:
        torch.manual_seed(2)
        return diffusion.DiffusionDecoder(CONFIG).eval().requires_grad_(False)

    def reference(self, d: diffusion.DiffusionDecoder, z: torch.Tensor, seed: int) -> torch.Tensor:
        """All tiles of all groups of frames, then the seams."""
        t, h, w = d.upsamples[3].stride
        scale = (t, h * d.patch, w * d.patch)
        size = [a // s for a, s in zip(self.TILES["tile"], scale)]
        step = [a // s for a, s in zip(self.TILES["stride"], scale)]
        least = [max(k4, -(-k5 // s)) for k4, k5, s in zip(d.det_stages[3][0].attn.kernel, d.stage5_kernel, (t, h, w))]
        feats = d.stages_1_to_3(z)
        grid = (feats.shape[1] - d.pad * 4, *feats.shape[2:4])
        cuts = [tiling.tile_intervals(*a) for a in zip(grid, size, step, least)]
        self.assertTrue(all(len(c) > 1 for c in cuts))

        def one(t0, t1, h0, h1, w0, w1):
            end = t1 == grid[0]
            ctx = d.stage_4(feats[:, t0 : feats.shape[1] if end else t1, h0:h1, w0:w1], drop_leading_frame=t0 == 0, crop_trailing_ghost=end)
            shape = (z.shape[0], 3, ctx.shape[1], ctx.shape[2] * d.patch, ctx.shape[3] * d.patch)
            return d.diffusion_step(ctx, d.noise(shape, z, seed + t0 * 1009 + h0 * 917 + w0 * 131))

        keep, over = [b * s for b, s in zip(step, scale)], [(a - b) * s for a, b, s in zip(size, step, scale)]
        groups = [all_then_blend([[one(*a, *b, *c) for c in cuts[2]] for b in cuts[1]], keep[1:], over[1:]) for a in cuts[0]]
        out = []
        for k, group in enumerate(groups):
            if k > 0:
                group = tiling.blend(groups[k - 1], group, over[0], 2)
            out.append(group[:, :, : keep[0] - (1 if k == 0 and scale[0] == 2 else 0)] if k < len(groups) - 1 else group)
        return torch.cat(out, dim=2)

    def test_the_picture_is_the_one_of_blending_all_tiles_together(self):
        d, z = self.decoder(), torch.randn(1, 8, 5, 3, 4, generator=torch.Generator().manual_seed(4))
        got = d.tiled(z, **self.TILES, seed=3)
        self.assertEqual(got.shape, (1, 3, 33, 96, 128))
        self.assertTrue(torch.equal(got, self.reference(d, z, 3)))

    def test_no_finished_tile_stays_on_the_card(self):
        d, z = self.decoder(), torch.randn(1, 8, 5, 3, 4)
        with FakeCuda() as card:
            d, z, step = d.to(CARD), z.to(CARD), d.diffusion_step
            done, there = [], []

            def counted(*args):
                there.append(sum(not ref.expired() for ref in done))
                out = step(*args)
                done.append(StorageWeakRef(out.untyped_storage()))
                return out

            d.diffusion_step = counted
            out = d.tiled(z, **self.TILES)
            where = out.device.type
        self.assertGreater(len(there), 8)
        self.assertEqual(max(there), 0)
        self.assertEqual(where, "cpu")


if __name__ == "__main__":
    unittest.main()
