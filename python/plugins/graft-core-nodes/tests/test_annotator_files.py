"""The files beside an annotator's weights: what an ONNX graph keeps its tensors in, and the config or tag list Graft downloads into a folder of
its own."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from graft_core.components import onnx
from graft_core.text.captioning import florence, tagger


class Reached(Exception):
    """The loader found its files and goes on to the weights."""


class AnnotatorFiles(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)

    def write(self, name: str, data: bytes = b"") -> Path:
        path = self.dir / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
        return path

    def test_a_graph_weighs_its_tensor_file_too(self):
        name = b"pose_data.bin"
        # TensorProto.external_data: field 13, a StringStringEntryProto of "location" and the file name
        entry = b"\x0a\x08location\x12" + bytes([len(name)]) + name
        graph = self.write("pose.onnx", b"\x08\x07" + (b"\x6a" + bytes([len(entry)]) + entry) * 3)
        self.write("pose_data.bin", bytes(1000))
        self.write("another.bin", bytes(500))
        self.assertEqual(onnx.nbytes(graph), graph.stat().st_size + 1000)
        alone = self.write("alone.onnx", bytes(70))
        self.assertEqual(onnx.nbytes(alone), 70)

    def test_the_tagger_takes_its_list_from_beside_the_file_or_its_own_folder(self):
        path = self.write("wd-tagger.safetensors")
        with self.assertRaises(FileNotFoundError):
            tagger.load(path, torch.float32)
        for list_ in ("selected_tags.csv", "wd-tagger-tags/selected_tags.csv"):
            self.write(list_, b"tag_id,name,category,count\n1,fox,0,9\n")
            with mock.patch("safetensors.torch.load_file", side_effect=Reached), self.assertRaises(Reached):
                tagger.load(path, torch.float32)
            (self.dir / "selected_tags.csv").unlink(missing_ok=True)

    def test_florence_takes_its_config_from_beside_the_file_or_its_own_folder(self):
        path = self.write("florence.safetensors")
        with self.assertRaises(FileNotFoundError):
            florence.load(path, torch.float32)
        for config in ("config.json", "florence-config/config.json"):
            made = self.write(config, b"{}")
            with mock.patch("transformers.AutoTokenizer.from_pretrained", side_effect=Reached) as read, self.assertRaises(Reached):
                florence.load(path, torch.float32)
            read.assert_called_once_with(str(made.parent))


if __name__ == "__main__":
    unittest.main()
