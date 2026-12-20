"""Reading model files and filling modules: one function each, and the tensors every pack's own copy gave."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import graft as g
import torch
from safetensors.torch import save_file
from torch import nn

from graft_core import packs
from graft_core.toolkit import weights

STATE = {"layer.weight": torch.arange(6.0).reshape(2, 3), "norm.bias": torch.ones(2)}


class Folder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)


class StateDicts(Folder):
    def same(self, got, want=STATE):
        self.assertEqual(sorted(got), sorted(want))
        for key, value in want.items():
            self.assertTrue(torch.equal(got[key], value), key)

    def test_every_container_and_wrapper(self):
        plain = self.folder / "model.safetensors"
        save_file(STATE, plain)
        self.same(weights.read_state_dict(plain))
        for wrapper in (None, "params_ema", "params", "state_dict", "model", "net_g", "g_ema"):
            with self.subTest(wrapper):
                path = self.folder / f"{wrapper}.pth"
                torch.save(STATE if wrapper is None else {wrapper: STATE, "step": 3}, path)
                self.same(weights.read_state_dict(str(path)))

    def test_the_prefix_of_a_parallel_run_goes(self):
        path = self.folder / "parallel.pt"
        torch.save({f"module.{k}": v for k, v in STATE.items()}, path)
        self.same(weights.read_state_dict(path))
        self.same(weights.read_state_dict(path, prefixes=["norm."]), {"norm.bias": STATE["norm.bias"]})

    def test_a_file_of_something_else_says_so(self):
        for name, value in (("number.pt", {"a": 1}), ("list.pt", [1]), ("empty.pt", {})):
            path = self.folder / name
            torch.save(value, path)
            with self.subTest(name), self.assertRaisesRegex(g.ModelLoadError, f"{name} does not hold a plain state dict of tensors"):
                weights.read_state_dict(path)
        broken = self.folder / "broken.safetensors"
        broken.write_bytes(b"no header")
        with self.assertRaisesRegex(g.ModelLoadError, "broken.safetensors cannot be read"):
            weights.read_state_dict(broken)

    def test_the_hash_of_a_file(self):
        path = self.folder / "any.bin"
        path.write_bytes(b"graft" * 1000)
        self.assertEqual(weights.file_sha256(path), hashlib.sha256(b"graft" * 1000).hexdigest())


class Storage(Folder):
    def test_the_choices_mean_what_they_did(self):
        self.assertEqual({label: weights.storage_dtype(label) for label in ("auto", "bf16", "fp16", "fp8_e4m3fn", "fp8_e5m2")},
                         {"auto": None, "bf16": torch.bfloat16, "fp16": torch.float16, "fp8_e4m3fn": torch.float8_e4m3fn, "fp8_e5m2": torch.float8_e5m2})
        with self.assertRaisesRegex(ValueError, "one of auto, bf16, fp16, fp8_e4m3fn, fp8_e5m2, not 'int4'"):
            weights.storage_dtype("int4")

    def test_the_old_import_path_is_the_same_function(self):
        from graft_core.flux import descriptors

        self.assertIs(descriptors.storage_dtype, weights.storage_dtype)
        self.assertIs(descriptors.estimate_bytes, weights.estimate_bytes)

    def test_the_bytes_follow_the_storage_of_the_linears(self):
        path = self.folder / "model.safetensors"
        save_file({"a.weight": torch.zeros(10, 20, dtype=torch.bfloat16), "b.bias": torch.zeros(7, dtype=torch.float32)}, path)
        self.assertEqual([weights.estimate_bytes(path, weights.storage_dtype(s)) for s in ("auto", "fp16", "fp8_e4m3fn")], [428, 428, 228])


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.one, self.norm, self.two = nn.Linear(64, 32), nn.LayerNorm(32), nn.Linear(32, 8)

    def forward(self, x):
        return self.two(self.norm(torch.relu(self.one(x))))


class Quantised(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.net = Net().eval().requires_grad_(False)
        self.x = torch.randn(3, 64)

    def test_there_is_one_load_quantized(self):
        from graft_core.components import quant

        self.assertFalse(hasattr(quant, "load_quantized"))

    def test_a_module_computes_what_its_weights_say(self):
        state = {k: v.clone() for k, v in self.net.state_dict().items()}
        got = weights.empty_module(Net)
        report = weights.load_quantized(got, {**state, "extra.bias": torch.zeros(1)}, device="cpu", compute_dtype=torch.float32, ignore_unexpected=["extra."])
        self.assertEqual((report.ignored, report.unfilled), (["extra.bias"], []))
        self.assertTrue(torch.equal(got(self.x), self.net(self.x)))
        with self.assertRaises(weights.LoadError):
            weights.load_quantized(weights.empty_module(Net), {**state, "extra.bias": torch.zeros(1)}, device="cpu", compute_dtype=torch.float32)

    def test_fp8_storage_is_the_quantised_weight_computed_in_full(self):
        got = weights.empty_module(Net)
        weights.load_quantized(got, dict(self.net.state_dict()), device="cpu", compute_dtype=torch.float32, storage=torch.float8_e4m3fn)
        want = Net().requires_grad_(False)
        want.load_state_dict(self.net.state_dict())
        for linear in (want.one, want.two):
            q, scale = weights.quantize_fp8_scaled(linear.weight)
            linear.weight.copy_(q.float() * scale.float())
        self.assertTrue(torch.allclose(got(self.x), want(self.x), atol=1e-6))

    def test_compressed_tensors_folders(self):
        from graft_core.components.quant.compressed import pack_int32

        generator = torch.Generator().manual_seed(1)
        for bits in (4, 8):
            values = torch.randint(-(1 << (bits - 1)), 1 << (bits - 1), (32, 64), dtype=torch.int8, generator=generator)
            scale = torch.rand(32, 2, generator=generator) * 0.1
            state = {"one.weight_packed": pack_int32(values, bits), "one.weight_scale": scale, "one.weight_shape": torch.tensor([32, 64]),
                     "one.bias": self.net.one.bias.clone()}
            out = packs.compressed_tensors_state(state, {"format": "pack-quantized", "num_bits": bits, "group_size": 32})
            self.assertEqual(sorted(out), ["one.bias", "one.weight"])
            want = values.float() * scale.repeat_interleave(32, 1)
            self.assertTrue(torch.allclose(out["one.weight"].dense(torch.float32), want))
            module = nn.ModuleDict({"one": nn.Linear(64, 32)})
            packs.hold_quantized(module, out, torch.float32)
            self.assertEqual(sorted(out), ["one.bias"])
            module.load_state_dict(out, strict=False, assign=True)
            self.assertTrue(torch.allclose(module["one"](self.x), nn.functional.linear(self.x, want, self.net.one.bias), atol=1e-5))
        with self.assertRaisesRegex(weights.UnsupportedFormat, "'sparse' is not supported"):
            packs.compressed_tensors_state({"one.weight_packed": torch.zeros(1)}, {"format": "sparse"})


if __name__ == "__main__":
    unittest.main()
