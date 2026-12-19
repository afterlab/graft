"""HunyuanVideo 1.5 without weights: the transformer on tiny random weights, the layout read back from its tensor shapes, and the
prompt helpers.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-hunyuan-video/tests`."""

from __future__ import annotations

import unittest

import torch

from graft_hunyuan_video import config as hc, network as hn

CFG = hn.HV15Config(hidden=64, heads=2, layers=1, refiner_layers=1, mlp_hidden=64, refiner_mlp_hidden=64, in_channels=6, out_channels=2,
                    text_dim=16, byt5_dim=8, byt5_hidden=16, vision_dim=8)


def tiny(cfg: hn.HV15Config = CFG) -> hn.HunyuanVideo15DiT:
    """Drawn weights: the released final layer starts at zero, which would make every output zero."""
    gen = torch.Generator().manual_seed(1)
    net = hn.HunyuanVideo15DiT(cfg)
    for _, p in net.named_parameters():
        p.data = torch.randn(p.shape, generator=gen) * 0.1
    return net.eval()


def inputs(batch: int = 1):
    gen = torch.Generator().manual_seed(2)
    return dict(x=torch.randn(batch, 6, 2, 4, 4, generator=gen), timestep=torch.full((batch,), 0.5), txt=torch.randn(batch, 5, 16, generator=gen),
                txt_mask=torch.ones(batch, 5, dtype=torch.bool))


class Transformer(unittest.TestCase):
    def test_a_forward_gives_the_latent_back_with_the_output_channels(self):
        with torch.no_grad():
            out = tiny()(**inputs())
        self.assertEqual(tuple(out.shape), (1, 2, 2, 4, 4))
        self.assertTrue(bool(torch.isfinite(out).all()))

    def test_glyph_and_image_tokens_change_the_prediction(self):
        net, args = tiny(), inputs()
        with torch.no_grad():
            base = net(**args)
            glyph = net(**args, byt5=torch.randn(1, 3, 8), byt5_mask=torch.tensor([[True, True, False]]))
            image = net(**args, vision=torch.randn(1, 4, 8))
        self.assertGreater(float((glyph - base).abs().max()), 1e-4)
        self.assertGreater(float((image - base).abs().max()), 1e-4)

    def test_a_padded_text_row_equals_the_same_text_alone(self):
        net, args = tiny(), inputs()
        padded = dict(args, txt=torch.cat([args["txt"], torch.randn(1, 2, 16)], dim=1),
                      txt_mask=torch.tensor([[True] * 5 + [False] * 2]))
        with torch.no_grad():
            self.assertTrue(torch.allclose(net(**args), net(**padded), atol=1e-4))

    def test_the_layout_is_read_back_from_the_tensor_shapes(self):
        shapes = {k: tuple(v.shape) for k, v in tiny().state_dict().items()}
        self.assertEqual(hn.config_from_shapes(shapes), CFG)

    def test_a_file_that_is_not_hunyuan_video_is_refused_by_name(self):
        with self.assertRaisesRegex(hn.NotHunyuanVideo15, "img_in.proj.weight"):
            hn.config_from_shapes({"a": (1,)})

    def test_the_rope_axes_cover_the_head_width(self):
        for hidden, heads in ((64, 2), (2048, 16), (128, 1)):
            cfg = hn.HV15Config(hidden=hidden, heads=heads)
            self.assertEqual(sum(cfg.rope_axes), cfg.head_dim)
        self.assertEqual(hn.HV15Config().rope_axes, (16, 56, 56))


class Prompts(unittest.TestCase):
    def test_quoted_text_goes_to_the_glyph_encoder_once_each(self):
        self.assertEqual(hc.glyph_text('a sign saying "Hello World"'), 'Text "Hello World". ')
        self.assertEqual(hc.glyph_text('"a" then "b" then "a"'), 'Text "a". Text "b". ')
        self.assertIsNone(hc.glyph_text("nothing quoted"))

    def test_the_variant_comes_from_the_file_name_or_its_metadata(self):
        self.assertEqual(hc.variant_of("hunyuanvideo1.5_480p_i2v.safetensors"), "480p_i2v")
        self.assertEqual(hc.variant_of("x_720p_t2v_distilled.safetensors"), "720p_t2v_distilled")
        self.assertEqual(hc.variant_of("x.safetensors", {"model_type": "720p_i2v"}), "720p_i2v")
        self.assertEqual(hc.variant_of("x.safetensors", meanflow=True), "480p_i2v_step_distilled")
        self.assertEqual(hc.variant_of("x_1080p.safetensors", sr=True), "1080p_sr_distilled")
        self.assertEqual(hc.variant_of("x.safetensors", sr=True), "720p_sr_distilled")


if __name__ == "__main__":
    unittest.main()
