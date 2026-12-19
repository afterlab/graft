"""Test files that load the pack as a worker does. A worker imports the pack's modules in its own order, and the choices of some nodes
follow that order, so such a file runs in a process of its own, whichever test files `unittest discover` imported before it:

    load_tests = own_process(__file__)
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from collections.abc import Callable
from pathlib import Path

INSIDE = "GRAFT_TEST_OWN_PROCESS"


def own_process(file: str) -> Callable[..., unittest.TestSuite]:
    class OwnProcess(unittest.TestCase):
        def runTest(self) -> None:
            done = subprocess.run([sys.executable, file], env={**os.environ, INSIDE: "1"}, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if done.returncode:
                self.fail("\n" + done.stderr[-12000:])
            print(f"{Path(file).name}: {done.stderr.strip().splitlines()[-3]}", flush=True)

        def __str__(self) -> str:
            return f"{Path(file).name} (in a process of its own)"

    def load_tests(_loader: unittest.TestLoader, tests: unittest.TestSuite, _pattern: str | None) -> unittest.TestSuite:
        return tests if os.environ.get(INSIDE) else unittest.TestSuite([OwnProcess()])

    return load_tests
