"""Building a module without weights affects only the thread that asks for it.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

PLUGINS = Path(__file__).parents[2] / "plugins"
sys.path[:0] = [str(PLUGINS / "graft-core-nodes" / "src")]

from torch import nn

from graft_core.loading.meta import empty_module


class EmptyModule(unittest.TestCase):
    def test_parameters_are_empty_and_buffers_are_real(self):
        module = empty_module(lambda: nn.BatchNorm1d(4))
        self.assertTrue(module.weight.is_meta)
        self.assertFalse(module.running_mean.is_meta)

    def test_two_loads_that_overlap(self):
        # The worker reads the next model ahead on a second thread; here that build starts first and ends last.
        inside, leave = threading.Event(), threading.Event()
        ahead = []

        def build() -> nn.Module:
            inside.set()
            leave.wait(10)
            return nn.Linear(4, 4)

        thread = threading.Thread(target=lambda: ahead.append(empty_module(build)))

        def overlapping() -> nn.Module:
            thread.start()
            inside.wait(10)
            return nn.Linear(4, 4)

        self.assertTrue(empty_module(overlapping).weight.is_meta)
        self.assertFalse(nn.Linear(4, 4).weight.is_meta, "this thread builds nothing without weights now")
        leave.set()
        thread.join()
        self.assertTrue(ahead[0].weight.is_meta)
        self.assertFalse(nn.Linear(4, 4).weight.is_meta)


if __name__ == "__main__":
    unittest.main()
