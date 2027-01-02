"""VAE decode plans for the pictures that are worked on at once: a decoder that takes one at a time needs no more room for twelve."""

from __future__ import annotations

import logging
import unittest
from contextlib import nullcontext
from types import SimpleNamespace

import graft as g
import torch
from diffusers import AutoencoderKL
from graft_core.components.vae.registry import vae_for
from graft_core.latent import nodes


def tiny_kl() -> AutoencoderKL:
    torch.manual_seed(0)
    return AutoencoderKL(down_block_types=["DownEncoderBlock2D"] * 4, up_block_types=["UpDecoderBlock2D"] * 4, block_out_channels=[4, 4, 4, 4],
                         layers_per_block=1, norm_num_groups=2, latent_channels=4).eval()


class Card:
    """A model manager whose card has room for the activations of `room` bytes; it keeps what was asked for."""

    def __init__(self, module, room: float) -> None:
        self.entry, self.room, self.planned = SimpleNamespace(module=module), room, []

    def materialize(self, _handle):
        return self.entry

    def fits(self, workspace, _entry) -> bool:
        return workspace <= self.room

    def use(self, _entry, workspace: int = 0):
        self.planned.append(workspace)
        return nullcontext()


class DecodeBatch(unittest.TestCase):
    def decode(self, card: Card, latent: torch.Tensor, descriptor: dict | None = None) -> torch.Tensor:
        vae = g.ModelHandle(descriptor={"key": "v", "arch": "sdxl", **(descriptor or {})}, key="v", arch="sdxl")
        ctx = SimpleNamespace(models=card, log=logging.getLogger("x"), check_cancelled=lambda: None)
        return nodes.vae_decode(ctx, vae=vae, latent=g.LatentValue(samples=latent, arch="sdxl"), tiled=False, tile_size=512, overlap=64)["image"].tensor

    def test_a_batch_decodes_whole_where_one_picture_does(self):
        module = tiny_kl()
        room = nodes.decode_workspace((1, 4, 128, 128), 8, module)  # one picture of 1024 px, no more
        latent = torch.randn(12, 4, 128, 128, generator=torch.Generator().manual_seed(1))
        together, alone = Card(module, room), Card(module, room)
        out = self.decode(together, latent)
        singles = torch.cat([self.decode(alone, item) for item in latent.split(1)])
        self.assertEqual(together.planned, [room])  # whole, not in tiles
        self.assertTrue(torch.equal(out, singles))

    def test_the_decoders_that_take_one_picture_at_a_time_say_so(self):
        for descriptor in ({}, {"vae": "flux2"}, {"vae": "ideogram46"}, {"vae": "h3_image"}, {"seamless": {"x": True, "y": True}}):
            with self.subTest(descriptor=descriptor):
                self.assertTrue(vae_for(descriptor).one_at_a_time)

    def test_a_video_decoder_keeps_its_plan(self):
        for name in ("wan21", "wan22"):
            self.assertFalse(vae_for({"vae": name}).one_at_a_time, name)
        module = tiny_kl()
        self.assertEqual(nodes.decode_workspace((2, 16, 5, 8, 8), 8, module), nodes.decode_workspace((10, 16, 8, 8), 8, module))


if __name__ == "__main__":
    unittest.main()
