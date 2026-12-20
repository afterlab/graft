"""The worker gives a node what the SDK promises: `graft.Context` and `graft.ModelManager` against the classes that implement them,
and against what the packs use."""

from __future__ import annotations

import inspect
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parents[2] / "plugins" / "graft-core-nodes" / "src"))

import graft as g
import torch
from graft import context
from graft_core.image.save import Written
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


class CacheFolder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)

    def ctx(self, plugin: str) -> SimpleNamespace:
        """`cache_dir` as a node of `plugin` gets it."""
        task = SimpleNamespace(_dirs=SimpleNamespace(cache=str(self.cache)), _task=SimpleNamespace(node_type=f"{plugin}@1.0/Node"))
        return SimpleNamespace(cache_dir=TaskContext.cache_dir.fget(task))

    def test_every_plugin_has_its_own(self):
        one, two = (self.ctx(p).cache_dir for p in ("acme.one", "acme.two"))
        (one / "state.json").write_text("one")
        (two / "state.json").write_text("two")
        self.assertEqual((self.ctx("acme.one").cache_dir / "state.json").read_text(), "one")
        self.assertEqual(sorted(p.name for p in self.cache.iterdir()), ["plugins"])

    def test_what_a_plugin_kept_in_the_shared_folder_is_there(self):
        (self.cache / "maps").mkdir()
        (self.cache / "maps" / "a.bin").write_bytes(b"a")
        (self.cache / "state.json").write_text("old")
        (self.cache / "written-files.txt").write_text("")
        folder = self.ctx("acme.one").cache_dir
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["maps", "state.json"])
        self.assertEqual((folder / "maps" / "a.bin").read_bytes(), b"a")
        self.assertEqual((self.cache / "state.json").read_text(), "old", "an alpha opened again still has it")
        (folder / "state.json").unlink()
        self.assertFalse((self.ctx("acme.one").cache_dir / "state.json").exists(), "copied once only")
        self.assertEqual(list(self.ctx("graft.media").cache_dir.iterdir()), [], "Graft's packs kept nothing else there")

    def test_the_list_of_written_files_is_one_for_all(self):
        theirs = self.cache / "a.png"
        theirs.write_bytes(b"")
        (self.cache / "written-files.txt").write_text(f"{theirs.resolve()}\n", encoding="utf-8")
        Written(self.ctx("graft.core"), "chosen").check([theirs])  # written by an alpha
        other = self.cache / "b.txt"
        other.write_bytes(b"")
        Written(self.ctx("graft.media"), "chosen").add(other)
        Written(self.ctx("acme.one"), "chosen").check([theirs, other])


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
