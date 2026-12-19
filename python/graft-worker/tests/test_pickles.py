"""Pickled model files are read weights-only in every pack; one that holds anything else is refused and runs no code.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

PLUGINS = Path(__file__).parents[2] / "plugins"
sys.path[:0] = [str(PLUGINS / p / "src") for p in ("graft-core-nodes", "graft-control", "graft-detect")]

import graft as g
import numpy as np
import torch

from graft_control.preprocess.common import read_weights
from graft_core.image.upscale import read_state_dict
from graft_detect.safe_load import load_checkpoint

WEIGHTS = {"layer.weight": torch.arange(6.0).reshape(2, 3)}


def detect_read(path: Path):
    return load_checkpoint(SimpleNamespace(name=path.name), path)


class RunsCode:
    def __init__(self, marker: Path):
        self.marker = marker

    def __reduce__(self):
        return os.mkdir, (str(self.marker),)


class Pickles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def saved(self, name: str, value, **kw) -> Path:
        torch.save(value, self.folder / name, **kw)
        return self.folder / name

    def test_weights_load_everywhere(self):
        for zipped in (True, False):
            path = self.saved("plain.pth", {"params": WEIGHTS}, _use_new_zipfile_serialization=zipped)
            for read in (read_state_dict, read_weights, lambda p: detect_read(p)["params"]):
                self.assertTrue(torch.equal(read(path)["layer.weight"], WEIGHTS["layer.weight"]))

    def test_training_records_beside_the_weights_load(self):
        path = self.saved("trained.pth", {"state_dict": WEIGHTS, "args": argparse.Namespace(lr=0.1), "best": np.float64(31.5), "epoch": np.int64(4)})
        self.assertIn("layer.weight", read_state_dict(path))
        self.assertIn("layer.weight", read_weights(path))

    def test_code_is_refused_and_does_not_run(self):
        marker = self.folder / "ran"
        for zipped in (True, False):
            path = self.saved("bad.pth", {"state_dict": WEIGHTS, "extra": RunsCode(marker)}, _use_new_zipfile_serialization=zipped)
            for read in (read_state_dict, read_weights, detect_read):
                with self.assertRaisesRegex(g.ModelLoadError, r"bad\.pth holds more than weights \(\w+\.mkdir\).*safetensors"):
                    read(path)
        self.assertFalse(marker.exists())

    def test_a_whole_network_is_refused_outside_detectors(self):
        path = self.saved("network.pth", torch.nn.Linear(2, 2))
        for read in (read_state_dict, read_weights):
            with self.assertRaisesRegex(g.ModelLoadError, "holds more than weights .*Linear"):
                read(path)

    def test_torchscript_and_damaged_files(self):
        script = self.folder / "script.pt"
        torch.jit.script(torch.nn.Linear(2, 2)).save(str(script))
        damaged = self.folder / "damaged.pt"
        damaged.write_bytes(b"not a model")
        for read in (read_state_dict, read_weights, detect_read):
            with self.assertRaisesRegex(g.ModelLoadError, "TorchScript program"):
                read(script)
            with self.assertRaisesRegex(g.ModelLoadError, r"damaged\.pt cannot be read"):
                read(damaged)

    @unittest.skipUnless(importlib.util.find_spec("ultralytics"), "needs ultralytics")
    def test_detector_networks_load(self):
        from ultralytics.nn.tasks import DetectionModel, SegmentationModel
        from ultralytics.utils import IterableSimpleNamespace

        for build, cfg in ((DetectionModel, "yolov8n.yaml"), (SegmentationModel, "yolo11n-seg.yaml"), (DetectionModel, "yolov9t.yaml"),
                           (DetectionModel, "yolov10n.yaml"), (DetectionModel, "yolo12n.yaml")):
            with self.subTest(cfg):
                net = build(cfg, verbose=False)
                net.args = IterableSimpleNamespace(imgsz=640)
                got = detect_read(self.saved("detector.pt", {"model": net}))["model"]
                self.assertEqual(type(got).__name__, build.__name__)


if __name__ == "__main__":
    unittest.main()
