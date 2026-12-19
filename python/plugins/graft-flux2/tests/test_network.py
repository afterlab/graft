"""FLUX.2 without weights: the transformer on tiny random weights and the errors of reading a file that is not one.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-flux2/tests`."""

from __future__ import annotations

import unittest

import torch

from graft_flux2 import network as fn

CONFIG = {"patch_size": 1, "in_channels": 8, "out_channels": 8, "num_layers": 1, "num_single_layers": 1, "attention_head_dim": 16,
          "num_attention_heads": 2, "joint_attention_dim": 24, "timestep_guidance_channels": 32, "mlp_ratio": 2.0, "axes_dims_rope": [4, 4, 4, 4],
          "rope_theta": 2000, "eps": 1e-6, "guidance_embeds": False}


def tiny(**changes) -> fn.Flux2Network:
    gen = torch.Generator().manual_seed(1)
    net = fn.Flux2Network.from_config({**CONFIG, **changes}).route_attention()
    for _, p in net.named_parameters():
        p.data = torch.randn(p.shape, generator=gen) * 0.1
    return net.eval()


def ids(images: int = 6, texts: int = 3):
    image, text = torch.zeros(images, 4), torch.zeros(texts, 4)
    image[:, 1] = torch.arange(images)
    text[:, 3] = torch.arange(texts)
    return image, text


class Transformer(unittest.TestCase):
    def run_net(self, net, hidden=None, text=None, **kw):
        image_ids, text_ids = ids()
        gen = torch.Generator().manual_seed(2)
        with torch.no_grad():
            return net(torch.randn(1, 6, 8, generator=gen) if hidden is None else hidden, torch.randn(1, 3, 24, generator=gen) if text is None else text,
                       torch.tensor([0.5]), image_ids, text_ids, **kw)

    def test_a_forward_predicts_every_image_token(self):
        out = self.run_net(tiny())
        self.assertEqual(tuple(out.shape), (1, 6, 8))
        self.assertTrue(bool(torch.isfinite(out).all()))

    def test_the_text_changes_the_prediction_and_the_same_inputs_repeat(self):
        net = tiny()
        hidden = torch.randn(1, 6, 8, generator=torch.Generator().manual_seed(3))
        first = self.run_net(net, hidden)
        self.assertTrue(torch.equal(first, self.run_net(net, hidden)))
        self.assertGreater(float((first - self.run_net(net, hidden, torch.randn(1, 3, 24))).abs().max()), 1e-4)

    def test_the_guidance_embedding_is_used_when_the_file_has_one(self):
        net = tiny(guidance_embeds=True)
        out = self.run_net(net, guidance=torch.tensor([3.5]))
        self.assertEqual(tuple(out.shape), (1, 6, 8))


class Files(unittest.TestCase):
    def test_a_file_without_the_flux2_marker_or_with_a_missing_tensor_is_refused(self):
        with self.assertRaisesRegex(fn.UnsupportedTransformer, "not a FLUX.2 transformer"):
            fn.config_from_shapes({})
        with self.assertRaisesRegex(fn.UnsupportedTransformer, "img_in.weight is missing"):
            fn.config_from_shapes({fn.MARKER: (1,)})


if __name__ == "__main__":
    unittest.main()
