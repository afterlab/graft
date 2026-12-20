"""The restoration pack's networks on tiny random weights: the SeedVR2 VAE gives the same picture in bands and chunks as in one
piece, RelayVSR fades over a window end, and the face networks are told apart by their tensors.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PLUGINS = Path(__file__).parents[2] / "plugins"
sys.path[:0] = [str(PLUGINS / "graft-core-nodes" / "src"), str(PLUGINS / "graft-restore" / "src")]

import numpy as np
import torch

from graft_restore.faces import align, network
from graft_restore.prepass import ffmpeg as prepass_ffmpeg
from graft_restore.relayvsr import config as relay, local, pipeline as relay_pipeline
from graft_restore.relayvsr.flash import RelayFlash
from graft_restore.relayvsr.wan import RelayWan
from graft_restore.seedvr2 import pipeline as seedvr2, vae as seedvr2_vae
from graft_restore.seedvr2.config import VAEConfig


def randomize(module: torch.nn.Module, scale: float = 0.05) -> torch.nn.Module:
    gen = torch.Generator().manual_seed(1)
    for name, p in module.named_parameters():
        noise = torch.randn(p.shape, generator=gen) * scale
        p.data = 1 + noise if name.endswith("weight") and p.ndim == 1 else noise
    return module.eval().requires_grad_(False)


class Stabilize(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg") and prepass_ffmpeg.has_filter("vidstabdetect"), "needs an ffmpeg with vidstab")
    def test_the_same_clip_gives_the_same_camera_path(self):
        """vidstab's threads wrote the motion they found in the order they finished, and the path fitted to it changed with it."""
        scene = torch.nn.functional.interpolate(torch.rand(1, 3, 60, 80, generator=torch.Generator().manual_seed(3)), size=(480, 640), mode="bicubic")[0].clamp(0, 1)
        shake = [(0, 0), (7, 3), (2, 8), (9, 1), (4, 6), (1, 2), (8, 8), (3, 0)]
        clip = torch.stack([scene[:, y:y + 360, x:x + 480] for x, y in shake]).permute(0, 2, 3, 1)
        found = set()
        for _ in range(6):
            with tempfile.TemporaryDirectory() as tmp:
                prepass_ffmpeg.run_discard(mock.Mock(cancelled=False), clip, "format=rgb24,vidstabdetect=result=t.trf", what="analysis", cwd=tmp)
                found.add(Path(tmp, "t.trf").read_bytes())
        self.assertEqual(len(found), 1)


class SeedVR2(unittest.TestCase):
    def setUp(self):
        self.vae = randomize(seedvr2_vae.SeedVR2VAE(VAEConfig(channels=[32, 32, 64, 64], latent=16, layers=2)))
        self.clip = torch.rand(1, 3, 9, 48, 64, generator=torch.Generator().manual_seed(2)) * 2 - 1

    def test_bands_and_chunks_equal_one_piece(self):
        with mock.patch.object(seedvr2_vae, "BAND_BYTES", 1 << 40):
            mean, std = self.vae.encode(self.clip, chunk=64)
            picture = self.vae.decode(mean, chunk=64)
        with mock.patch.object(seedvr2_vae, "BAND_BYTES", 1):
            banded = self.vae.encode(self.clip)
            result = self.vae.decode(mean)
        self.assertEqual(result.shape, self.clip.shape)
        self.assertLess(float((banded[0] - mean).abs().max() / mean.abs().max()), 1e-5)
        self.assertLess(float((banded[1] - std).abs().max() / std.abs().max()), 1e-5)
        self.assertLess(float((result - picture).abs().max() / picture.abs().max()), 1e-5)

    def test_the_carried_frames_do_not_hold_the_feature_map(self):
        conv = randomize(seedvr2_vae.CausalConv3d(4, 4, 3, padding=1))
        conv.state = "init"
        conv(torch.rand(1, 4, 6, 16, 16))
        self.assertEqual(conv.memory.shape[2], 2)
        self.assertEqual(conv.memory.untyped_storage().nbytes(), conv.memory.numel() * 4)

    def test_tiles_shrink_only_when_the_card_needs_it(self):
        self.assertEqual(seedvr2.fit_tile(960, 960, 16, 1024, lambda size: True), 0)
        self.assertEqual(seedvr2.fit_tile(2048, 2048, 1, 1024, lambda size: True), 1024)
        half = seedvr2.workspace(512, 512, 17)
        self.assertEqual(seedvr2.fit_tile(960, 960, 16, 1024, lambda size: size <= half), 512)
        self.assertEqual(seedvr2.fit_tile(960, 960, 16, 0, lambda size: False), 256)


class RelayVSR(unittest.TestCase):
    def setUp(self):
        wan = relay.WanConfig(dim=256, heads=8, layers=1, ffn=64, text_dim=16, lq_hidden1=8, lq_hidden2=16, window=(2, 3))
        flash = relay.FlashConfig(dim=128, depth=1, heads=2, kv_heads=1, hidden=32, encoder=(8, 8, 8), head_dim_out=32, video_window=(4, 4),
                                  start_window=(4, 4), end_window=(4, 4), condition_window=(4, 4))
        self.wan, self.flash = randomize(RelayWan(wan), 0.2), randomize(RelayFlash(flash), 0.2)
        self.frames = torch.rand(1, 20, 28, 3, generator=torch.Generator().manual_seed(3)).expand(10, -1, -1, -1)  # a still clip

    def upscale(self, blend: int) -> torch.Tensor:
        noise = lambda k, shape: torch.randn(shape, generator=torch.Generator().manual_seed(k))
        return relay_pipeline.upscale(self.wan, self.flash, self.frames, window=5, noise=noise, prompt=torch.ones(3, 16),
                                      device=torch.device("cpu"), blend=blend)

    def test_detail_fades_over_a_window_end(self):
        sharp, soft = self.upscale(0), self.upscale(2)
        step = lambda out: float((out[5] - out[4]).abs().mean())
        self.assertTrue(torch.equal(sharp[:5], soft[:5]))
        self.assertGreater(step(sharp), 0)
        self.assertLess(step(soft), 0.5 * step(sharp))
        self.assertTrue(torch.equal(sharp[7], soft[7]))

    def test_the_masks_of_a_clip_are_dropped_after_it(self):
        self.upscale(0)
        self.assertEqual(len(local._plans), 0)


class Faces(unittest.TestCase):
    def ramp(self, size: int, scale: float = 1.0) -> np.ndarray:
        at = ((np.arange(round(size * scale)) + 0.5) / scale - 0.5) / size  # the value at a pixel's centre
        return np.repeat((at[None, :] * np.ones_like(at)[:, None])[..., None], 3, axis=2).astype(np.float32)

    def test_a_face_at_the_border_sees_the_picture_mirrored(self):
        face, _ = align.crop(np.full((200, 200, 3), 0.1, np.float32), align.TEMPLATE * 0.4 + [-40, 60])
        self.assertLess(float(np.abs(face - 0.1).max()), 1e-6)

    def test_an_upscaled_paste_lies_on_the_picture(self):
        face, m = align.crop(self.ramp(256), align.TEMPLATE * 0.3 + [50, 50])
        base = self.ramp(256, 2.0)
        self.assertLess(float(np.abs(align.paste(base, face, m, 2.0, 1.0) - base).max()), 2e-4)

    def build(self, state: dict) -> network.FaceNet:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "faces.ckpt"
            torch.save(state, path)
            return network.build(path, path.name)

    def test_restoreformer_plus_plus_is_read_from_its_release_file(self):
        net = randomize(network.RestoreFormerPlusPlus())
        state = {"state_dict": {f"vqvae.{k}": v for k, v in net.state_dict().items()}}
        built = self.build(state)
        self.assertEqual(built.arch, "RestoreFormer++")
        self.assertEqual(len(built.net.decoder.up[4].attn), 3)
        self.assertEqual(built.net.decoder.up[4].attn[0].head_size, 4)
        self.assertEqual(built.run(torch.rand(1, 3, 512, 512)).shape, (1, 3, 512, 512))

    def test_another_network_is_refused_by_name(self):
        with self.assertRaisesRegex(Exception, "faces.ckpt is not a face restoration network"):
            self.build({"a.weight": torch.zeros(2, 2)})


if __name__ == "__main__":
    unittest.main()
