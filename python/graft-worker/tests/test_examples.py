"""The example plugins can be copied out of the repository: nothing in them points at a file outside their folder.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import tomllib
import unittest
from pathlib import Path

EXAMPLES = Path(__file__).parents[3] / "examples" / "plugins"


class Examples(unittest.TestCase):
    def test_nothing_outside_the_folder(self):
        plugins = sorted(p.parent for p in EXAMPLES.glob("*/pyproject.toml"))
        self.assertGreaterEqual(len(plugins), 2)
        for plugin in plugins:
            with self.subTest(plugin.name):
                for name in ("pyproject.toml", "uv.lock"):
                    self.assertNotIn("../", (plugin / name).read_text(encoding="utf-8"))
                project = tomllib.loads((plugin / "pyproject.toml").read_text(encoding="utf-8"))["project"]
                self.assertFalse([d for d in project["dependencies"] if d.startswith(("graft-sdk", "graft-worker"))])


if __name__ == "__main__":
    unittest.main()
