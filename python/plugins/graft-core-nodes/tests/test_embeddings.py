"""`embedding:name` in a prompt: found in every model folder of the app, also through links."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import graft as g
import graft.folders
import torch
from safetensors.torch import save_file

from graft_core.text.cache.key import embeddings_digest
from graft_core.text.embeddings import EmbeddingTable, find_embedding


class Find(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "models"
        self.folder = self.root / "embeddings"
        self.folder.mkdir(parents=True)
        self.addCleanup(graft.folders.provide, ())
        env = mock.patch.dict(os.environ)  # as the app starts a worker: no GRAFT_MODEL_DIRS
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("GRAFT_MODEL_DIRS", None)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({"emb_params": torch.ones(2, 768)}, path)
        return path

    def test_in_a_folder_of_preferences(self):
        path = self.save(self.folder / "styles" / "Soft.safetensors")
        with self.assertRaises(g.UserError):
            find_embedding("soft")
        graft.folders.provide([str(self.root)])
        self.assertEqual([find_embedding(n) for n in ("soft", "styles/soft", "SOFT.safetensors")], [path] * 3)
        self.assertEqual(len(EmbeddingTable().tokenize("embedding:soft", lambda _w: [])), 2)
        self.assertNotIn("missing", embeddings_digest("a embedding:soft"))

    @unittest.skipIf(os.name == "nt", "links need rights on Windows")
    def test_through_links_and_a_loop_ends(self):
        self.save(self.root.parent / "elsewhere" / "soft.safetensors")
        (self.folder / "linked").symlink_to(self.root.parent / "elsewhere", target_is_directory=True)
        (self.folder / "loop").symlink_to(self.folder, target_is_directory=True)
        graft.folders.provide([self.root])
        self.assertEqual(find_embedding("soft"), self.folder / "linked" / "soft.safetensors")
        with self.assertRaises(g.UserError):
            find_embedding("not there")


if __name__ == "__main__":
    unittest.main()
