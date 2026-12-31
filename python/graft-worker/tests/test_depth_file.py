"""Depth Anything V2 as Graft downloads it: the one weights file, without the config.json of its repository.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

PLUGINS = Path(__file__).parents[2] / "plugins"
sys.path[:0] = [str(PLUGINS / "graft-core-nodes" / "src"), str(PLUGINS / "graft-control" / "src")]

import graft as g
import torch
from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation, Dinov2Config

from graft_control.preprocess import depth


class DepthFile(unittest.TestCase):
    def test_the_file_alone_gives_what_the_folder_gives(self):
        backbone = Dinov2Config(hidden_size=64, num_hidden_layers=12, num_attention_heads=1, image_size=70, patch_size=14, out_indices=[3, 6, 9, 12],
                                apply_layernorm=True, reshape_hidden_states=False)
        config = DepthAnythingConfig(backbone_config=backbone, patch_size=14, reassemble_hidden_size=64, neck_hidden_sizes=[8, 16, 24, 32],
                                     fusion_hidden_size=16, head_hidden_size=12)
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp:
            whole = Path(tmp) / "whole"
            DepthAnythingForDepthEstimation(config).save_pretrained(whole)
            alone = Path(tmp) / "depth_anything_v2_small.safetensors"
            shutil.copy(whole / "model.safetensors", alone)
            picture = torch.rand(1, 3, 70, 98)
            with torch.inference_mode():
                want, got = (depth.build(p)(pixel_values=picture).predicted_depth for p in (whole / "model.safetensors", alone))
            self.assertGreater(float(want.std()), 0)
            torch.testing.assert_close(got, want)
            metric = Path(tmp) / "depth_anything_v2_metric_indoor.safetensors"  # its answer needs the largest distance, which only the config has
            shutil.copy(alone, metric)
            with self.assertRaisesRegex(g.UserError, "config.json"):
                depth.build(metric)


if __name__ == "__main__":
    unittest.main()
