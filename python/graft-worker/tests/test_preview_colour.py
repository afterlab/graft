"""Previews of unfinished steps: the small SDXL decoder tints them (the published network does the same), so for
SDXL the colour of the first part of a run comes from the linear map and the detail stays the decoder's; a finished
run is the decoder alone. Also: `taef1.safetensors` in diffusers' key names is read. No weights are used: the
decoders are random networks of the right shape."""

from __future__ import annotations

import contextlib
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from graft_worker import _protocol as p
from graft_worker import preview, taesd
from graft_worker.executor import Executor
from safetensors.torch import save_file


def diffusers_names(state: dict) -> dict:
    """The decoder's keys as diffusers' AutoencoderTiny files have them: no clamp in the list, so layer N is N - 1, and an
    encoder next to it."""
    out = {f"decoder.layers.{int(k.split('.')[0]) - 1}.{k.split('.', 1)[1]}": v for k, v in state.items()}
    out["encoder.layers.0.weight"] = torch.zeros(64, 3, 3, 3)
    return out


class ReadsDiffusersNames(unittest.TestCase):
    def test_taef1_file_loads_and_decodes_like_the_reference_names(self):
        torch.manual_seed(0)
        net = taesd._build(torch, 16)
        x = torch.randn(1, 16, 6, 6)
        with tempfile.TemporaryDirectory() as tmp:
            save_file(diffusers_names(net.state_dict()), str(Path(tmp) / "taef1.safetensors"))
            save_file(net.state_dict(), str(Path(tmp) / "taesd.safetensors"))
            taesd._cache.clear()
            theirs = taesd.decoder_for(torch, "taef1", "cpu", Path(tmp) / "taef1.safetensors")
            plain = taesd.decoder_for(torch, "taesd", "cpu", Path(tmp) / "taesd.safetensors")
        self.assertTrue(torch.equal(taesd.decode(torch, theirs, x, None), taesd.decode(torch, plain, x, None)))
        taesd._cache.clear()


class Recolour(unittest.TestCase):
    def test_the_share_is_all_then_a_ramp_then_none_and_only_for_sdxl(self):
        self.assertEqual([taesd.colour_share("sdxl", v) for v in (0.0, 0.4, 1.0)], [1.0, 1.0, 0.0])
        self.assertEqual(taesd.colour_share("sdxl", 0.85), 0.0)
        self.assertAlmostEqual(taesd.colour_share("sdxl", 0.625), 0.5)
        self.assertEqual(taesd.colour_share("sdxl.something", 0.1), 1.0, "dotted ids resolve to the family")
        for arch in ("sd15", "zimage", "flux1.dev", "wan22", None):
            self.assertEqual(taesd.colour_share(arch, 0.0), 0.0)

    def test_colour_moves_to_the_map_and_detail_stays(self):
        g = torch.Generator().manual_seed(1)
        true = torch.rand(8, 8, 3, generator=g) * 0.5 + 0.25  # the colour, one pixel per latent cell
        smooth = torch.nn.functional.interpolate(true.permute(2, 0, 1)[None], scale_factor=8, mode="bilinear")[0].permute(1, 2, 0)
        detail = (torch.rand(64, 64, 3, generator=g) - 0.5) * 0.1
        tinted = (smooth + detail + torch.tensor([-0.05, -0.08, 0.1])).clamp(0, 1)  # violet-ish
        out = taesd.recolour(torch, tinted, true, 1.0)
        cells = lambda t: torch.nn.functional.avg_pool2d(t.permute(2, 0, 1)[None], 32)  # noqa: E731
        self.assertLess(float((cells(out) - cells(true.repeat_interleave(8, 0).repeat_interleave(8, 1))).abs().max()), 0.02)
        self.assertGreater(float((cells(tinted) - cells(smooth)).abs().max()), 0.07, "the test picture is tinted")
        fine = lambda t: t - torch.nn.functional.interpolate(torch.nn.functional.avg_pool2d(t.permute(2, 0, 1)[None], 8), scale_factor=8)[0].permute(1, 2, 0)  # noqa: E731
        self.assertLess(float((fine(out) - fine(tinted)).abs().mean()), 0.01, "the detail is the decoder's")
        self.assertTrue(torch.equal(taesd.recolour(torch, tinted, true, 0.0), tinted))
        half = taesd.recolour(torch, tinted, true, 0.5)
        self.assertLess(float((cells(half) - cells(tinted)).abs().mean()), float((cells(out) - cells(tinted)).abs().mean()))


class SharedLatents(unittest.TestCase):
    def test_z_image_shows_the_colours_of_the_latents_it_shares(self):
        """Its live preview was three raw channels as red, green and blue: a violet picture on green."""
        saved = dict(preview._MATRICES)
        self.addCleanup(lambda: (preview._MATRICES.clear(), preview._MATRICES.update(saved)))
        preview.register_matrix("flux1", [[0.0] * 3] * 16, [0.2, 0.6, 0.9])
        flat = lambda arch: np.frombuffer(preview._mapped(torch.randn(1, 16, 4, 4), arch, 64)[2], np.uint8).reshape(-1, 3)  # noqa: E731
        self.assertTrue(np.array_equal(flat("zimage"), flat("flux1.dev")))
        self.assertEqual(taesd.LATENT_SCALE["zimage"], taesd.LATENT_SCALE["flux1"], "or the map would not fit")
        preview.register_matrix("zimage", [[0.0] * 3] * 16, [0.0, 0.0, 0.0])
        self.assertEqual(int(flat("zimage").max()), 0, "a map of its own goes first")


class Previews(unittest.TestCase):
    """The worker's preview of an SDXL latent with a random decoder and a map that is one colour everywhere."""

    COLOUR = (0.2, 0.6, 0.9)

    def setUp(self):
        torch.manual_seed(3)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        (Path(self.tmp.name) / "vae_approx").mkdir()
        save_file(taesd._build(torch, 4).state_dict(), str(Path(self.tmp.name) / "vae_approx" / "taesdxl.safetensors"))
        for d in (taesd._cache, taesd._missing, taesd.failed):
            d.clear()
        self.addCleanup(preview.configure, "latent_rgb")
        preview.configure("taesd")
        self.saved = dict(preview._MATRICES), dict(preview._LAYERS)
        self.addCleanup(self.restore)
        preview._LAYERS.pop("sdxl", None)
        preview.register_matrix("sdxl", [[0.0] * 3] * 4, list(self.COLOUR))
        import graft.folders

        graft.folders.provide((Path(self.tmp.name),))
        self.addCleanup(graft.folders.provide, ())
        self.x = torch.randn(1, 4, 8, 8) * 0.3

    def restore(self):
        preview._MATRICES.clear()
        preview._MATRICES.update(self.saved[0])
        preview._LAYERS.clear()
        preview._LAYERS.update(self.saved[1])

    def picture(self, progress, arch="sdxl"):
        w, h, rgb = preview.latent_rgb(self.x, arch, 4096, progress)
        self.assertEqual((w, h), (64, 64), "the decoder drew it")
        return np.frombuffer(rgb, np.uint8).reshape(h, w, 3).astype(np.float32) / 255

    def test_an_early_step_takes_its_colour_from_the_map_a_finished_one_does_not(self):
        early, done = self.picture(0.1), self.picture(1.0)
        self.assertLess(float(np.abs(early.mean((0, 1)) - np.array(self.COLOUR)).max()), 0.06)
        self.assertGreater(float(np.abs(done.mean((0, 1)) - np.array(self.COLOUR)).max()), 0.1, "the decoder alone is not the map")
        self.assertTrue(np.array_equal(self.picture(0.85), done), "from 85 % of the run on it is the decoder alone")
        self.assertTrue(np.array_equal(self.picture(1.0), self.picture(1.0)))

    def test_a_family_that_does_not_need_it_is_never_recoloured(self):
        save_file(taesd._build(torch, 4).state_dict(), str(Path(self.tmp.name) / "vae_approx" / "taesd.safetensors"))
        preview.register_matrix("sd15", [[0.0] * 3] * 4, list(self.COLOUR))
        self.addCleanup(preview._MATRICES.pop, "sd15", None)
        self.assertTrue(np.array_equal(self.picture(0.0, "sd15"), self.picture(1.0, "sd15")))

    def test_without_a_map_for_the_channels_the_decoder_stands_alone(self):
        preview._MATRICES.pop("sdxl")
        self.assertTrue(np.array_equal(self.picture(0.0), self.picture(1.0)))

    def test_the_context_tells_the_preview_how_far_the_sampler_is(self):
        shown = []

        def sampler(ctx):
            cb = ctx.step_callback(10, arch="sdxl")
            for step in (0, 4, 9):
                cb(step, self.x)
            return {}

        node = SimpleNamespace(node_type="t@1/Node", spec={"inputs": [], "outputs": [], "type_params": []}, fn=sampler)
        models = SimpleNamespace(begin_call=lambda _s: None, begin_task=lambda *_a, **_k: None, end_task=lambda: None, reporting=lambda _say: contextlib.nullcontext())
        sent: list = []
        ex = Executor(worker_id="w", send=sent.append, plugins=SimpleNamespace(by_entry={"e": node}, failed={}),
                      store=SimpleNamespace(next_id=lambda: 0, release=lambda _r: None, sizes=lambda _i: []), models=models,
                      settings=SimpleNamespace(memory_mode="auto", device_index=0, preview_method="latent_rgb"),
                      dirs=SimpleNamespace(temp="", cache="", outputs=""), torch=torch)
        wire = {"task": 1, "job": "j", "node_path": "n", "node_type": "t@1/Node", "entry": "e", "inputs": {}, "want": [],
                "preview": {"enabled": True, "max_side": 4096, "min_interval_ms": 0, "method": "taesd"}, "model_roots": [self.tmp.name]}
        ex.run(p.Execute.from_wire(wire), threading.Event())
        self.assertIsInstance(sent[-1], p.WorkerResult, sent[-1])
        shown = [np.frombuffer(m.rgb, np.uint8).reshape(m.height, m.width, 3) for m in sent if isinstance(m, p.Preview)]
        self.assertEqual(len(shown), 3)
        for got, progress in zip(shown, (0.1, 0.5, 1.0)):
            want = (self.picture(progress) * 255 + 0.5).astype(np.uint8)
            self.assertLessEqual(int(np.abs(got.astype(int) - want.astype(int)).max()), 1, f"progress {progress}")


if __name__ == "__main__":
    unittest.main()
