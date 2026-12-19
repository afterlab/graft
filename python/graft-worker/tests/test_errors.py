"""What the user is told for each kind of error: the kind, the first line as the message, a hint, the rest as the detail.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PLUGINS = Path(__file__).parents[2] / "plugins"
sys.path[:0] = [str(PLUGINS / "graft-core-nodes" / "src")]

import graft as g
import torch
from graft_core.audio import ops
from graft_core.components.quant import UnsupportedFormat
from graft_core.components.quant.detect import detect_scheme
from graft_core.loading.meta import LoadError, assign_weights, empty_module
from graft_core.loading.state_dict import TensorInfo, WeightsFormatError, read_header
from graft_core.text.registry import NotAnEncoder
from graft_worker.errors import HINTS, MESSAGE_LIMIT, error_info
from torch import nn

TEXT = "the first line\nthe second line\n\nthe last"


def info(exc: type[BaseException], text: str = TEXT):
    try:
        raise exc(text)
    except BaseException as e:  # noqa: BLE001
        return error_info(e)


class Errors(unittest.TestCase):
    def test_the_kind_message_hint_and_detail_of_each_class(self):
        for exc, kind in {
            NotAnEncoder: "model_load", g.ModelLoadError: "model_load", LoadError: "model_load", WeightsFormatError: "model_load",
            g.Unsupported: "unsupported", UnsupportedFormat: "unsupported", NotImplementedError: "unsupported",
            g.Dependency: "dependency",
        }.items():
            with self.subTest(exc.__name__):
                e = info(exc)
                self.assertEqual((e.kind, e.message, e.hint), (kind, "the first line", HINTS.get(kind)))
                self.assertIn("Traceback", e.detail)
                self.assertTrue(e.detail.rstrip().endswith("the second line\n\nthe last"), e.detail)
        for exc in (g.UserError, ops.AudioError):
            with self.subTest(exc.__name__):
                e = info(exc)
                self.assertEqual((e.kind, e.message, e.hint, e.detail), ("invalid_input", "the first line", None, "the second line\n\nthe last"))
        e = info(RuntimeError)
        self.assertEqual((e.kind, e.message, e.hint), ("internal", "RuntimeError: the first line", None))
        self.assertIn("the last", e.detail)

    def test_out_of_memory_in_every_dress(self):
        """torch's class, the host's, the CUDA runtime's plain error, and what torch.compile wraps around a compiled block's."""
        wrapped = RuntimeError("backend='inductor' raised:")
        wrapped.__cause__ = torch.OutOfMemoryError("CUDA out of memory.")
        for exc in (MemoryError(), torch.OutOfMemoryError("CUDA out of memory."), RuntimeError("CUDA error: out of memory"),
                    RuntimeError("cuFFT error: CUFFT_ALLOC_FAILED"), wrapped):
            with self.subTest(str(exc)):
                self.assertEqual(error_info(exc).kind, "out_of_memory")
        told = g.UserError("the picture is too large for this model")
        told.__cause__ = torch.OutOfMemoryError("CUDA out of memory.")  # the node says what to do: that stays the message
        for exc, kind in ((RuntimeError("shape mismatch"), "internal"), (told, "invalid_input")):
            self.assertEqual(error_info(exc).kind, kind)

    def test_one_line_needs_no_detail_and_a_long_one_is_kept_there(self):
        self.assertIsNone(info(g.UserError, "wrong size").detail)
        long = "x" * (MESSAGE_LIMIT + 50)
        e = info(g.UserError, long + "\nmore")
        self.assertEqual((e.message, e.detail), (long[:MESSAGE_LIMIT], long + "\nmore"))
        self.assertEqual(info(g.UserError, "").message, "UserError")

    def test_the_toolkit_raises_them(self):
        with self.assertRaises(LoadError) as caught:
            assign_weights(empty_module(lambda: nn.Linear(2, 2)), {"weight": torch.zeros(2, 2)}, device="cpu")
        self.assertIsInstance(caught.exception, g.ModelLoadError)
        self.assertIn("bias", str(caught.exception))
        with self.assertRaises(WeightsFormatError):
            read_header(__file__)
        with self.assertRaises(g.Unsupported):
            detect_scheme({"a.weight": TensorInfo("I8", (4, 4))})
        with self.assertRaises(g.UserError):
            ops.check(torch.zeros(3))

    def test_code_that_catches_the_built_in_classes_still_does(self):
        self.assertTrue(issubclass(LoadError, RuntimeError))
        for exc in (WeightsFormatError, UnsupportedFormat, ops.AudioError):
            self.assertTrue(issubclass(exc, ValueError))
        self.assertFalse(issubclass(UnsupportedFormat, LoadError))


if __name__ == "__main__":
    unittest.main()
