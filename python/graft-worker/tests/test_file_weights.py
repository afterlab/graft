"""Weights that leave the card go back to the file they came from, also on a system that does not say which pages of a mapping were written.

Run in a worker environment (torch, any build): `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import contextlib
import gc
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from graft_worker.models import ModelManager, SimulatedBackend, offload

LAYERS, DIM = 4, 256
WEIGHT = DIM * DIM * 4


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(torch.nn.Linear(DIM, DIM, bias=False) for _ in range(LAYERS))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


@contextlib.contextmanager
def unknown_pages():
    """A system without `preadv`, as Windows is: nothing is read past the mapping and no page is known to be the file's."""
    preadv = getattr(os, "preadv", None)
    if preadv is not None:
        del os.preadv
    try:
        yield
    finally:
        if preadv is not None:
            os.preadv = preadv


class Case(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.dir.cleanup)
        self.addCleanup(gc.collect)  # Windows does not delete a file that is still mapped
        self.path = Path(self.dir.name) / "net.safetensors"
        self.write(0)
        ModelManager(torch, backend=SimulatedBackend(1 << 34))  # as in a worker: made before any model is read
        self.x = torch.randn(2, DIM, generator=torch.Generator().manual_seed(1))

    def write(self, seed: int, path: Path | None = None) -> None:
        torch.manual_seed(seed)
        save_file({k: v.contiguous() for k, v in Net().state_dict().items()}, str(path or self.path))

    def load(self) -> Net:
        with torch.device("meta"):
            net = Net()
        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            net.load_state_dict({k: f.get_tensor(k) for k in f.keys()}, assign=True)
        return net.requires_grad_(False)

    def places(self, net: Net) -> list[int]:
        return [layer.weight.data_ptr() for layer in net.layers]


class BackToTheFile(Case):
    def test_an_unchanged_model_is_dropped_and_not_copied(self):
        for pages in (contextlib.nullcontext, unknown_pages):
            with self.subTest(pages.__name__), pages():
                net = self.load()
                own, want = self.places(net), net(self.x)
                for _ in range(2):
                    offload.to_device(torch, net, "cpu")
                    self.assertFalse(set(own) & set(self.places(net)))
                    self.assertTrue(torch.equal(net(self.x), want))
                    self.assertEqual(offload.to_host(torch, net), {"rebound": LAYERS * WEIGHT, "copied": 0})
                    self.assertEqual(self.places(net), own)
                    self.assertTrue(torch.equal(net(self.x), want))

    def test_a_patched_weight_is_kept_and_the_others_are_dropped(self):
        with unknown_pages():
            net = self.load()
            own = self.places(net)
            offload.to_device(torch, net, "cpu")
            net.layers[1].weight.data.add_(0.5)
            want = net(self.x)
            self.assertEqual(offload.to_host(torch, net), {"rebound": (LAYERS - 1) * WEIGHT, "copied": WEIGHT})
            self.assertEqual([a == b for a, b in zip(self.places(net), own)], [True, False, True, True])
            self.assertTrue(torch.equal(net(self.x), want))

    def test_what_was_written_into_the_mapping_meanwhile_does_not_come_back(self):
        for pages in (contextlib.nullcontext, unknown_pages):
            with self.subTest(pages.__name__), pages():
                net = self.load()
                mapped, want = net.layers[2].weight.data, net(self.x)
                offload.to_device(torch, net, "cpu")
                mapped.add_(1.0)
                self.assertGreaterEqual(offload.to_host(torch, net)["copied"], WEIGHT)  # and one beside it that shares a page
                self.assertTrue(torch.equal(net(self.x), want))

    @unittest.skipIf(sys.platform == "win32", "Windows does not let a mapped file be written or replaced")
    def test_a_file_that_was_replaced_meanwhile_is_not_trusted(self):
        def rewritten():
            other = Path(self.dir.name) / "other.safetensors"
            self.write(5, other)
            data = other.read_bytes()
            with self.path.open("r+b") as f:
                f.write(data)
            os.utime(self.path, ns=(1, 1))  # whatever the clock of the file system can tell apart

        def replaced():
            other = Path(self.dir.name) / "other.safetensors"
            self.write(6, other)
            os.replace(other, self.path)

        for change in (rewritten, replaced):
            for pages in (contextlib.nullcontext, unknown_pages):
                with self.subTest(change.__name__, pages=pages.__name__), pages():
                    self.write(0)
                    net = self.load()
                    want = net(self.x)
                    offload.to_device(torch, net, "cpu")
                    change()
                    offload.to_host(torch, net)
                    self.assertTrue(torch.equal(net(self.x), want))
                    offload.to_device(torch, net, "cpu")
                    self.assertTrue(torch.equal(net(self.x), want))

    @unittest.skipIf(sys.platform == "win32", "Windows does not let a mapped file be written")
    def test_blocks_that_stay_on_the_card_outlive_a_change_of_their_file(self):
        net = self.load()
        want = net(self.x)
        with torch.inference_mode():
            s = offload.install(torch, net, "cpu", available=None)
            data = bytearray(self.path.read_bytes())
            data[-LAYERS * WEIGHT:] = bytes(LAYERS * WEIGHT)
            with self.path.open("r+b") as f:
                f.write(data)
            os.utime(self.path, ns=(1, 1))
            s.remove()
            self.assertTrue(torch.equal(net(self.x), want))

    def test_a_file_torch_maps_itself_counts_too(self):
        path = Path(self.dir.name) / "net.pt"
        torch.save(Net().state_dict(), path)
        with unknown_pages():
            net = Net()
            net.load_state_dict(torch.load(path, mmap=True, weights_only=True), assign=True)
            offload.to_device(torch, net.requires_grad_(False), "cpu")
            self.assertEqual(offload.to_host(torch, net)["copied"], 0)


class KnownMappings(Case):
    def test_the_place_in_the_file_is_the_one_linux_names(self):
        net = self.load()
        for layer in net.layers:
            there = offload.FileMap()
            with unknown_pages():
                path, offset = offload.FileMap().locate(layer.weight.data)
            if there.enabled:
                self.assertEqual((os.path.realpath(path), offset), there.locate(layer.weight.data))
            with open(path, "rb") as f:
                f.seek(offset)
                self.assertEqual(f.read(WEIGHT), layer.weight.numpy().tobytes())

    def test_a_tensor_of_its_own_has_no_file(self):
        with unknown_pages():
            self.assertIsNone(offload.FileMap().locate(torch.zeros(DIM, DIM)))
            net = self.load()
            self.assertIsNone(offload.FileMap().locate(net.layers[0].weight.data.clone()))

    def test_a_mapping_is_forgotten_with_its_last_tensor(self):
        """Its addresses may belong to something else then."""
        net = self.load()
        last = net.layers[0].weight.data
        at = last.data_ptr()
        del net
        gc.collect()
        self.assertIsNotNone(offload._mapping_of(at, WEIGHT))
        del last
        gc.collect()
        self.assertIsNone(offload._mapping_of(at, WEIGHT))


if __name__ == "__main__":
    unittest.main()
