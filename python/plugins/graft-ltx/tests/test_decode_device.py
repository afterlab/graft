"""The LTX video VAE gives its frames in the computer's memory, as the other VAEs do, and makes no second copy of them on the card."""

from __future__ import annotations

import unittest

import torch
from graft_core_dev.tiny.fake_cuda import CARD, FakeCuda
from torch.overrides import TorchFunctionMode, resolve_name

from graft_ltx.vae import model

FRAMES = (1, 3, 9, 64, 64)


class Decoder(torch.nn.Module):
    """Gives a clip in the weights' dtype, on their device."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))

    def forward(self, z, causal: bool = False):
        return torch.linspace(-2.0, 2.0, 3 * 9 * 64 * 64).reshape(FRAMES).to(z.device, z.dtype)


class Clips(TorchFunctionMode):
    """The names of the calls that made a tensor as large as the clip on the card."""

    def __init__(self, card):
        super().__init__()
        self.card, self.made = card, []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor) and out.numel() == torch.Size(FRAMES).numel() and self.card.holds(out):
            self.made.append((resolve_name(func) or str(func), out.dtype))
        return out


class DecodeDevice(unittest.TestCase):
    def test_the_frames_are_on_the_processor(self):
        with FakeCuda() as card:
            vae = torch.nn.Module()
            vae.decoder, vae.kind = Decoder(), "conv"
            vae.register_buffer("latents_mean", torch.zeros(4))
            vae.register_buffer("latents_std", torch.ones(4))
            vae.to(CARD)
            with Clips(card) as clips:
                out = model.decode(vae, torch.zeros(1, 4, 2, 2, 2))
            self.assertEqual(out.device.type, "cpu")
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual((float(out.min()), float(out.max())), (0.0, 1.0))
        self.assertEqual({dtype for _, dtype in clips.made}, {torch.bfloat16}, clips.made)  # the decoder's own, nothing after it


if __name__ == "__main__":
    unittest.main()
