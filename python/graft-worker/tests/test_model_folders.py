"""The model folders a task brings with it: where the small preview decoders and the embeddings are found. The app knows them from
Preferences; the worker's environment does not."""

from __future__ import annotations

import contextlib
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import graft as g
import graft.folders
import torch
from graft_worker import _protocol as p
from graft_worker import preview, taehv, taesd
from graft_worker.executor import Executor
from safetensors.torch import save_file


def link(at: Path, target: Path) -> None:
    """A folder link as a user makes one; on Windows a junction, which needs no rights."""
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(at))
    else:
        at.symlink_to(target, target_is_directory=True)


class ModelFolders(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.sent: list = []
        for d in (taesd._cache, taesd._missing, taesd.failed, taehv._cache, taehv._missing, taehv.failed):
            d.clear()
        self.addCleanup(graft.folders.provide, ())
        self.addCleanup(preview.configure, "latent_rgb")
        env = mock.patch.dict(os.environ)  # as the app starts a worker: no GRAFT_MODEL_DIRS
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("GRAFT_MODEL_DIRS", None)

    def run_task(self, fn, message: dict):
        node = SimpleNamespace(node_type="t@1/Node", spec={"inputs": [], "outputs": [], "type_params": []}, fn=fn)
        models = SimpleNamespace(begin_call=lambda _s: None, begin_task=lambda *_a, **_k: None, end_task=lambda: None, reporting=lambda _say: contextlib.nullcontext())
        ex = Executor(worker_id="w", send=self.sent.append, plugins=SimpleNamespace(by_entry={"e": node}, failed={}),
                      store=SimpleNamespace(next_id=lambda: 0, release=lambda _r: None, sizes=lambda _i: []), models=models,
                      settings=SimpleNamespace(memory_mode="auto", device_index=0, preview_method="latent_rgb"),
                      dirs=SimpleNamespace(temp="", cache="", outputs=""), torch=torch)
        wire = {"task": 1, "job": "j", "node_path": "n", "node_type": "t@1/Node", "entry": "e", "inputs": {}, "want": [],
                "preview": {"enabled": True, "max_side": 4096, "min_interval_ms": 0, "method": "taesd"}, **message}
        self.sent.clear()
        ex.run(p.Execute.from_wire(wire), threading.Event())
        self.assertIsInstance(self.sent[-1], p.WorkerResult, self.sent[-1])
        return [m for m in self.sent if isinstance(m, p.Preview)]

    def sampler(self, ctx):
        ctx.preview(torch.zeros(1, 4, 8, 8), arch="sdxl")
        return {}

    def linked(self, name: str) -> Path:
        """A model folder whose `vae_approx` is a link to a folder elsewhere with a (random) decoder."""
        elsewhere, root = self.tmp / f"{name}-elsewhere", self.tmp / name
        elsewhere.mkdir()
        root.mkdir()
        save_file(taesd._build(torch, 4).state_dict(), elsewhere / "taesdxl.safetensors")
        link(root / "vae_approx", elsewhere)
        return root

    def test_a_decoder_in_a_linked_folder_of_preferences_is_used(self):
        shown = self.run_task(self.sampler, {"model_roots": [str(self.tmp / "gone"), str(self.linked("models"))]})
        self.assertEqual([(m.width, m.height) for m in shown], [(64, 64)], "8x the latent: the decoder drew it")

    def test_a_folder_added_while_graft_runs_counts_from_the_next_task(self):
        before = self.tmp / "before"
        before.mkdir()
        with self.assertLogs("graft.preview", "WARNING") as logs:
            for _ in range(2):
                shown = self.run_task(self.sampler, {"model_roots": [str(before)]})
                self.assertEqual((shown[0].width, shown[0].height), (8, 8), "the linear map")
        self.assertEqual(len(logs.output), 1, "said once")
        shown = self.run_task(self.sampler, {"model_roots": [str(before), str(self.linked("added"))]})
        self.assertEqual((shown[0].width, shown[0].height), (64, 64))

    def test_a_video_decoder_is_found_the_same_way(self):
        root = self.tmp / "video"
        (root / "vae_approx").mkdir(parents=True)
        save_file(taehv._build(torch, [8, 8, 8, 8], 24, [1, 2, 2], 2, taehv.SPACE_UP).state_dict(), root / "vae_approx" / "taeh3.safetensors")

        def video(ctx):
            ctx.preview(torch.zeros(1, 24, 1, 4, 6), arch="h3")
            return {}

        shown = self.run_task(video, {"model_roots": [str(root)]})
        self.assertEqual((shown[0].width, shown[0].height), (6 * 16, 4 * 16))

    def test_a_task_of_an_app_before_0_1_1_uses_the_variable(self):
        listed = self.linked("listed")
        os.environ["GRAFT_MODEL_DIRS"] = os.pathsep.join(["", str(listed)])
        shown = self.run_task(self.sampler, {})
        self.assertEqual((shown[0].width, shown[0].height), (64, 64))
        self.assertEqual(g.model_folders(), (listed,))

    def test_what_a_task_brings_comes_before_the_variable(self):
        os.environ["GRAFT_MODEL_DIRS"] = str(self.tmp / "other")
        self.run_task(lambda _ctx: {}, {"model_roots": [str(self.tmp)]})
        self.assertEqual(g.model_folders(), (self.tmp,))


if __name__ == "__main__":
    unittest.main()
