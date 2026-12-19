"""The stem separation pack on tiny random weights: a mono RoFormer checkpoint separates a stereo clip.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import contextlib
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

PLUGINS = Path(__file__).parents[2] / "plugins"
sys.path[:0] = [str(PLUGINS / p / "src") for p in ("graft-core-nodes", "graft-stems")]

import graft as g
import torch
from safetensors.torch import save_file

from graft_stems import nodes
from graft_stems.roformer import load, model as rm


def context() -> SimpleNamespace:
    models = SimpleNamespace(get=lambda key, *, load, **kw: SimpleNamespace(module=load()), use=lambda entry, **kw: contextlib.nullcontext())
    return SimpleNamespace(models=models, device=None, log=logging.getLogger("test"), check_cancelled=lambda: None, progress=lambda *a: None)


class RoFormerChannels(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def checkpoint(self, *, stereo: bool) -> Path:
        torch.manual_seed(3)
        cfg = rm.Config(arch="bs_roformer", dim=64, depth=1, heads=1, dim_head=64, time_depth=1, freq_depth=1, ff_mult=1,
                        mask_hidden_layers=1, mlp_expansion=1, final_norm=True, stereo=stereo, num_bands=2, freqs_per_bands=(512, 513))
        state = {k: v.contiguous() for k, v in rm.Roformer(cfg).state_dict().items() if not k.endswith("rotary_embed.freqs")}
        path = self.folder / f"{'stereo' if stereo else 'mono'}.safetensors"
        save_file(state, str(path))
        self.assertEqual(load.build(path)[0].channels, 2 if stereo else 1)
        return path

    def separate(self, path: Path, clip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = nodes.separate_stems(context(), audio=g.AudioValue(clip, 44100), model=SimpleNamespace(path=str(path), name=path.name, sha256=""),
                                   chunk_size=16384, overlap=2, precision="fp32")
        return out["stem"].waveform[0], out["remainder"].waveform[0]

    def test_mono_model_takes_each_channel_by_itself(self):
        path = self.checkpoint(stereo=False)
        clip = torch.rand(1, 2, 30000, generator=torch.Generator().manual_seed(1)) - 0.5
        stem, rest = self.separate(path, clip)
        self.assertEqual(tuple(stem.shape), (2, 30000))
        self.assertTrue(torch.allclose(stem + rest, clip[0], atol=1e-5))
        left, _ = self.separate(path, clip[:, :1])
        self.assertTrue(torch.allclose(stem[0], left[0], atol=1e-5))
        self.assertTrue(torch.allclose(left[0], left[1], atol=1e-5))

    def test_stereo_model(self):
        stem, _ = self.separate(self.checkpoint(stereo=True), torch.rand(1, 2, 30000) - 0.5)
        self.assertEqual(tuple(stem.shape), (2, 30000))


if __name__ == "__main__":
    unittest.main()
