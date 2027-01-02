"""The size the loaders plan with is the size the weights of a file take, whatever dtype its header names."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from graft_core.loading.state_dict import read_header
from graft_core.loading.storage import estimate_bytes, storage_dtype
from safetensors.torch import save_file

DTYPES = [torch.bool, torch.uint8, torch.int8, torch.int16, torch.uint16, torch.int32, torch.uint32, torch.int64, torch.uint64,
          torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.complex64, torch.float8_e4m3fn, torch.float8_e5m2,
          torch.float8_e4m3fnuz, torch.float8_e5m2fnuz]


class EstimateSizes(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def write(self, tensors: dict[str, torch.Tensor]) -> Path:
        path = self.dir / "w.safetensors"
        save_file(tensors, path)
        return path

    def test_every_type_a_header_can_name_has_its_size(self):
        for dtype in DTYPES:
            with self.subTest(dtype=dtype):
                weight = torch.empty(64, 64, dtype=dtype)
                path = self.write({"w": weight})
                self.assertEqual(estimate_bytes(path, None), weight.numel() * weight.element_size(), read_header(path)[0]["w"].dtype)

    def test_an_int8_file_is_counted_at_its_size(self):
        # What the int8 files are made of: the weights, a scale per row, and the note beside each layer.
        path = self.write({f"{i}.{name}": t for i in range(4) for name, t in (
            ("weight", torch.zeros(512, 512, dtype=torch.int8)), ("weight_scale", torch.zeros(512, 1)),
            ("comfy_quant", torch.zeros(24, dtype=torch.uint8)))})
        size = path.stat().st_size  # what Load SenseNova and Load SANA 2.5 go by
        for label in ("auto", "bf16", "fp8_e4m3fn"):  # int8 weights stay int8 whatever floats are stored as
            with self.subTest(weight_dtype=label):
                self.assertAlmostEqual(estimate_bytes(path, storage_dtype(label)) / size, 1.0, delta=0.01)


if __name__ == "__main__":
    unittest.main()
