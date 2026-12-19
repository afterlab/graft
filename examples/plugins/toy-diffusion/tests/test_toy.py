"""Tests of the toy plugin's files and model, on the CPU. The weights are made by the plugin's own script into a temporary folder.

    PYTHONPATH=src python -m unittest discover -s tests
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

import graft as g
import torch
from safetensors.torch import save_file

from example_toy import files
from example_toy.model import loras

PLUGIN = Path(__file__).resolve().parents[1]


def make_weights(folder: Path) -> None:
    spec = importlib.util.spec_from_file_location("make_weights", PLUGIN / "tools" / "make_weights.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with contextlib.redirect_stdout(io.StringIO()):
        module.main(folder)


class ToyFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.tmp.name)
        make_weights(cls.folder)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_header_says_format_and_storage(self):
        for name, fmt, storage in (("toy-denoiser.safetensors", "safetensors", "bf16"),
                                   ("toy-denoiser-fp8.safetensors", "safetensors", "fp8_e4m3fn"),
                                   ("toy-denoiser-Q8_0.gguf", "gguf", "Q8_0")):
            with self.subTest(name):
                info = files.inspect(self.folder / name)
                self.assertEqual((info.format, info.storage, info.hidden), (fmt, storage, 64))

    def test_a_file_that_is_not_a_toy_denoiser_is_a_model_load_error(self):
        other = self.folder / "other.safetensors"
        save_file({"weight": torch.zeros(2, 2)}, str(other))
        with self.assertRaises(g.ModelLoadError):
            files.inspect(other)

    def test_the_three_storages_agree_on_the_picture(self):
        noise = torch.randn(1, 3, 16, 16, generator=torch.Generator().manual_seed(1)) * 0.5 + 0.5
        out = {name: files.load(self.folder / name)(noise, 0.5)
               for name in ("toy-denoiser.safetensors", "toy-denoiser-fp8.safetensors", "toy-denoiser-Q8_0.gguf")}
        base = out["toy-denoiser.safetensors"]
        self.assertEqual(base.shape, noise.shape)
        self.assertLess((out["toy-denoiser-Q8_0.gguf"] - base).abs().mean().item(), 0.05)
        self.assertLess((out["toy-denoiser-fp8.safetensors"] - base).abs().mean().item(), 0.2)

    def test_a_lora_is_a_side_path_taken_off_again(self):
        module = files.load(self.folder / "toy-denoiser.safetensors")
        x = torch.rand(1, 3, 16, 16)
        before = module(x, 0.5)
        down, up, scale = files.read_lora(self.folder / "toy-palette-lora.safetensors")
        with loras(module, [(down, up, scale)]):
            patched = module(x, 0.5)
        self.assertFalse(torch.allclose(before, patched))
        self.assertTrue(torch.equal(before, module(x, 0.5)))


if __name__ == "__main__":
    unittest.main()
