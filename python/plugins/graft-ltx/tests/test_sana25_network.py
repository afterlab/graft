"""SANA-Video 2.5's network against the release code (`sana25_release.py`, NVlabs/Sana, Apache-2.0) on tiny random weights: the same
state dict loads into both and the velocities of both streams agree, for the base and the few-step model, with padded text. Both run
in float64, so the port's float32 rotary (the release rotates in float64) does not blur the comparison.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-ltx/tests`."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import torch

from graft_ltx.sana25.audio import AudioConfig
from graft_ltx.sana25.linear_attn import softmax_layers
from graft_ltx.sana25.network import NetConfig, SanaVideo25, config_from

HAVE_DIFFUSERS = importlib.util.find_spec("diffusers") is not None


def release():
    spec = importlib.util.spec_from_file_location("sana25_release", Path(__file__).with_name("sana25_release.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TINY = NetConfig(depth=4, hidden_size=64, num_heads=4, in_channels=8, linear_head_dim=16, softmax_head_dim=32, text_channels=48,
                 text_group_channels=16, attn_res_block_size=2,
                 audio=AudioConfig(latent_channels=8, hidden_size=32, depth=4, num_heads=4, video_hidden_size=64, text_channels=48))


def reference_model(R, fewstep: bool):
    video = R.SanaVideo25Vision(depth=4, hidden_size=64, num_heads=4, patch_size=(1, 1, 1), in_channels=8, caption_channels=64, linear_head_dim=16,
                                softmax_head_dim=32, class_dropout_prob=0.0, text_channels=48, text_group_channels=16, attn_res_block_size=2)
    model = R.SanaVideo25Model(video, R.AudioTransformerConfig(latent_channels=8, hidden_size=32, depth=4, num_heads=4, video_hidden_size=64,
                                                               text_channels=48))
    if fewstep:
        R.enable_fewstep(model)
    gen = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * 0.3)
    return model.double().eval()


def inputs(fewstep: bool):
    gen = torch.Generator().manual_seed(5)
    video = torch.randn(2, 8, 3, 4, 6, generator=gen)
    audio = torch.randn(2, 20, 8, generator=gen)
    text = torch.randn(2, 7, 48, generator=gen) * 3
    mask = torch.ones(2, 7, dtype=torch.long)
    mask[1, 5:] = 0
    args = dict(video=video, audio=audio, video_sigma=torch.tensor([0.9471688271, 0.4612543286]), audio_sigma=torch.tensor([0.8, 0.31]),
                text=text, text_mask=mask, fps=torch.tensor([24.0, 24.0]))
    if fewstep:
        args.update(target_video_sigma=torch.tensor([0.0, 0.2]), target_audio_sigma=torch.tensor([0.0, 0.1]))
    return args


@unittest.skipUnless(HAVE_DIFFUSERS, "the release reference imports diffusers' rotary helper")
class SameAsRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.R = release()

    def check(self, fewstep: bool):
        ref = reference_model(self.R, fewstep)
        ours = SanaVideo25(TINY if not fewstep else NetConfig(**{**TINY.__dict__, "fewstep": True})).double().eval()
        ours.load_state_dict(ref.state_dict(), strict=True)
        args = {k: v.double() if v.is_floating_point() else v for k, v in inputs(fewstep).items()}
        with torch.no_grad():
            want_v, want_a = ref(**args)
            got_v, got_a = ours(**args)
        self.assertEqual(got_v.shape, want_v.shape)
        self.assertEqual(got_a.shape, want_a.shape)
        torch.testing.assert_close(got_v, want_v, rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(got_a, want_a, rtol=1e-9, atol=1e-9)

    def test_base_model(self):
        self.check(False)

    def test_fewstep_model(self):
        self.check(True)

    def test_the_names_are_the_releases(self):
        ref = reference_model(self.R, True)
        ours = SanaVideo25(NetConfig(**{**TINY.__dict__, "fewstep": True}))
        self.assertEqual(sorted(ours.state_dict()), sorted(ref.state_dict()))
        self.assertEqual([k for k, kind in enumerate(ours.video.attention_types) if kind == "softmax"],
                         list(self.R.get_softmax_layer_indices(4, 0.25)))


class Layout(unittest.TestCase):
    def test_one_dense_layer_in_four(self):
        self.assertEqual(softmax_layers(40), [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])

    def test_the_few_step_model_needs_target_sigmas(self):
        model = SanaVideo25(TINY)
        with self.assertRaisesRegex(ValueError, "target sigmas"):
            model(**inputs(True))

    def test_sizes_come_from_the_files_tensors(self):
        with torch.device("meta"):
            model = SanaVideo25(NetConfig(**{**TINY.__dict__, "fewstep": True}))
        shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
        cfg = config_from(shapes)
        self.assertTrue(cfg.fewstep)
        self.assertEqual((cfg.depth, cfg.hidden_size, cfg.in_channels, cfg.linear_head_dim, cfg.text_channels),
                         (4, 64, 8, 16, 48))
        self.assertEqual((cfg.audio.hidden_size, cfg.audio.num_heads, cfg.audio.latent_channels), (32, 4, 8))



class FeedForward(unittest.TestCase):
    def test_a_long_clip_runs_the_feed_forward_in_pieces_with_the_same_output(self):
        from unittest import mock

        from graft_ltx.sana25.linear_attn import SwiGLU

        torch.manual_seed(0)
        ff = SwiGLU(16, 64).double()
        x = torch.randn(1, 37, 16, dtype=torch.float64)
        whole = ff(x)
        calls = []
        run = ff._run
        with mock.patch.object(SwiGLU, "PIECE", 8), mock.patch.object(ff, "_run", side_effect=lambda p: calls.append(p.shape[-2]) or run(p)):
            pieces = ff(x)
        self.assertEqual(calls, [8, 8, 8, 8, 5])
        torch.testing.assert_close(pieces, whole, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
