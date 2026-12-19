"""The worker gives a node what the SDK promises: `graft.Context` and `graft.ModelManager` against the classes that implement them,
and against what the packs use."""

from __future__ import annotations

import inspect
import re
import unittest
from pathlib import Path

import graft as g
import torch
from graft import context
from graft_worker.context import TaskContext
from graft_worker.models import ModelManager

REPO = Path(__file__).resolve().parents[3]


def public(cls: type) -> dict[str, object]:
    return {name: member for name, member in vars(cls).items() if not name.startswith("_")}


def promised(protocol: type) -> set[str]:
    return set(public(protocol)) | set(protocol.__annotations__)


class Promise(unittest.TestCase):
    def assert_kept(self, protocol: type, implementation: type) -> None:
        for name, member in public(protocol).items():
            ours = inspect.getattr_static(implementation, name, None)
            self.assertIsNotNone(ours, f"{implementation.__name__} has no {name}")
            self.assertIs(isinstance(member, property), isinstance(ours, property), name)
            if isinstance(member, property):
                continue

            def shape(fn):
                return [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()]

            self.assertEqual(shape(member), shape(getattr(implementation, name)), name)

    def test_the_context(self):
        self.assert_kept(context.Context, TaskContext)
        source = inspect.getsource(TaskContext.__init__)
        for name in context.Context.__annotations__:
            self.assertIn(f"self.{name} = ", source)

    def test_the_model_manager(self):
        self.assert_kept(context.ModelManager, ModelManager)

    def test_the_packs_use_only_what_is_promised(self):
        """Whatever else the worker's classes have is the worker's own. One exception: the core pack's `memory_override`."""
        unpromised = []
        for file in sorted(REPO.glob("python/plugins/*/src/**/*.py")):
            text = file.read_text(encoding="utf-8")
            for protocol, ours, pattern in ((context.Context, TaskContext, r"\bctx\.([a-z_]+)"), (context.ModelManager, ModelManager, r"\bctx\.models\.([a-z_]+)")):
                names = set(re.findall(pattern, text)) & set(public(ours))
                unpromised += [f"{file.relative_to(REPO).as_posix()}: {name}" for name in sorted(names - promised(protocol))]
        self.assertEqual(unpromised, ["python/plugins/graft-core-nodes/src/graft_core/loading/memory.py: begin_task"])


class Pictures(unittest.TestCase):
    def test_one_picture_per_item_and_one_pixel_per_cell(self):
        samples = torch.randn(2, 4, 6, 5)
        pictures = g.latent_rgb(g.LatentValue(samples=samples, arch="no_such_arch"))
        self.assertIsInstance(pictures, g.ImageValue)
        self.assertEqual(tuple(pictures.tensor.shape), (2, 6, 5, 3))
        self.assertTrue(0.0 <= float(pictures.tensor.min()) and float(pictures.tensor.max()) <= 1.0)
        video = g.latent_rgb(g.LatentValue(samples=torch.randn(1, 4, 3, 6, 5), arch="no_such_arch"))
        self.assertEqual(tuple(video.tensor.shape), (1, 6, 5, 3))


if __name__ == "__main__":
    unittest.main()
