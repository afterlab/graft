"""`python -m graft check` on the plugin: the manifest is current and the declarations agree with it."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1]


class GraftCheck(unittest.TestCase):
    def test_graft_check_is_ok(self):
        done = subprocess.run([sys.executable, "-m", "graft", "check", str(PLUGIN)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), "ok")


if __name__ == "__main__":
    unittest.main()
