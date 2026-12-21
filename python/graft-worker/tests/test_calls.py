"""A `call`: a function no node is behind, as the assistant runs its steps. What it streams, how it ends, and what its models
leave to the runs.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import os
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import graft as g
import torch
from graft_worker import _protocol as p
from graft_worker import context
from graft_worker.context import TaskContext
from graft_worker.executor import Executor
from graft_worker.models import SimulatedBackend
from graft_worker.models.manager import ModelManager, ModelOutOfMemory
from test_plugins import Plugins, load_of

GB = 1_000_000_000

STEPS = '''
import time
import graft

def answer(ctx, *, words, so_far=None):
    for n in range(len((so_far or {}).get("answer", "").split()), words):
        ctx.check_cancelled()
        ctx.stream("answer", f"w{n} ")
        time.sleep(0.004)
    ctx.stream("tool", "{}")
    return {"stop": "end", "roots": [str(r) for r in graft.model_folders()], "dir": ctx.cache_dir.name}

def refuses(ctx):
    ctx.stream("answer", "half a w")
    raise graft.UserError("no such picture")

def bad_result(ctx):
    return {"tensor": object()}
'''


class Calls(Plugins):
    """Through a real worker process."""

    def setUp(self):
        super().setUp()
        root = self.plugin("acme_steps", "")
        (root / "src" / "acme_steps" / "steps.py").write_text(STEPS, encoding="utf-8")
        (self.dir / "models").mkdir()
        self.fake, init = self.host(load_of(root, "acme.steps"))
        self.seen: list[str] = []
        self.task = 0
        self.fake.handshake(init)
        self.fake.say = self.seen.append

    def call(self, entry: str, *, plugin: str = "acme.steps", cancel_after: float | None = None, **params) -> object:
        self.seen.clear()
        self.task += 1
        return self.fake.run_task(p.Call(task=self.task, plugin=plugin, entry=entry, params=params, model_roots=[str(self.dir / "models")]),
                                  cancel_after=cancel_after, timeout=60)

    def lines(self, kind: str) -> list[str]:
        return [line for line in self.seen if kind in line]

    def test_a_call_streams_and_returns(self):
        end = self.call("acme_steps.steps:answer", words=50)
        self.assertIsInstance(end, p.WorkerDone, end)
        self.assertEqual((end.result["stop"], end.result["dir"]), ("end", "acme.steps"))
        self.assertEqual(end.result["roots"], [str(self.dir / "models")])
        chunks = self.lines("text_chunk")
        # 200 ms of writing: pieces come at most 30 times a second, and the last one before the end of the task.
        self.assertGreater(len(chunks), 2)
        self.assertLess(len(chunks), 30)
        self.assertIn("port=tool", chunks[-1])
        self.assertIn("text_chunk", "".join(self.seen[-3:]))

    def test_a_call_goes_on_from_what_was_written(self):
        end = self.call("acme_steps.steps:answer", words=4, so_far={"answer": "w0 w1 w2 "})
        self.assertIsInstance(end, p.WorkerDone, end)
        said = "".join(self.lines("port=answer"))
        self.assertIn("w3", said)
        self.assertNotIn("w2", said)

    def test_cancelled_between_two_words(self):
        started = time.monotonic()
        end = self.call("acme_steps.steps:answer", words=100_000, cancel_after=0.3)
        self.assertIsInstance(end, p.WorkerCancelled)
        self.assertLess(time.monotonic() - started, 5)
        self.assertIsInstance(self.call("acme_steps.steps:answer", words=1), p.WorkerDone)

    def test_a_failure_says_why_and_what_was_written_comes_first(self):
        end = self.call("acme_steps.steps:refuses")
        self.assertEqual((end.error.kind, end.error.message), ("invalid_input", "no such picture"))
        self.assertEqual(len(self.lines("half a w")), 1)
        end = self.call("acme_steps.steps:bad_result")
        self.assertEqual(end.error.kind, "internal")

    def test_only_functions_of_the_plugin_itself(self):
        for plugin, entry in (("acme.steps", "os:getcwd"), ("acme.steps", "acme_steps.steps:nothing"), ("acme.steps", "acme_steps.steps"),
                              ("acme.steps", ""), ("acme.steps", "..steps:answer"), ("other", "acme_steps.steps:answer")):
            end = self.call(entry, plugin=plugin)
            self.assertIsInstance(end, p.WorkerFailed, entry)
            self.assertEqual(end.error.kind, "unsupported", f"{plugin} {entry}: {end.error.message}")


class Stream(unittest.TestCase):
    def setUp(self):
        self.sent: list[object] = []
        self.cancel = threading.Event()
        self.ctx = TaskContext(
            task=p.Execute(task=7, job="j", node_path="n", node_type="t@1/N", entry="e", inputs={}, want=[], preview=p.PreviewSpec(enabled=False, max_side=8, min_interval_ms=1)),
            send=self.sent.append, cancel=self.cancel, torch=None, device="cpu", memory_mode="auto", models=None,
            dirs=SimpleNamespace(temp="", cache="", outputs=""), preview_enabled=False)
        self.now = 100.0
        clock = mock.patch.object(context, "time", SimpleNamespace(monotonic=lambda: self.now))
        clock.start()
        self.addCleanup(clock.stop)

    def said(self) -> list[tuple[str, str]]:
        return [(c.port, c.text) for c in self.sent]

    def test_pieces_wait_for_each_other_and_keep_their_order(self):
        self.ctx.stream("thinking", "a")
        self.assertEqual(self.said(), [("thinking", "a")])
        for port, text in (("thinking", "b"), ("thinking", "c"), ("answer", "d"), ("answer", ""), ("thinking", "é😀")):
            self.ctx.stream(port, text)
        self.assertEqual(len(self.sent), 1)
        self.now += 0.04
        self.ctx.check_cancelled()
        self.assertEqual(self.said()[1:], [("thinking", "bc"), ("answer", "d"), ("thinking", "é😀")])
        self.ctx.stream("answer", "e")
        self.assertEqual(len(self.sent), 4)
        self.ctx.flush()
        self.assertEqual(self.said()[-1], ("answer", "e"))
        self.ctx.flush()
        self.assertEqual(len(self.sent), 5)

    def test_only_the_newest_picture_waits(self):
        def pictures(*greys: float) -> g.ImageValue:
            return g.ImageValue(torch.tensor(greys).reshape(-1, 1, 1, 1).expand(-1, 600, 1200, 3))

        self.ctx.stream("pictures", pictures(0.0))
        self.ctx.stream("pictures", pictures(0.2, 0.4))
        self.ctx.stream("pictures", pictures(0.6))
        self.ctx.stream("other", pictures(1.0))
        self.ctx.stream("pictures", pictures())
        self.assertEqual(len(self.sent), 1)
        self.ctx.flush()  # as the end of the task does
        self.assertEqual([(c.port, c.index, c.width, c.height, c.rgb[0]) for c in self.sent],
                         [("pictures", 0, 400, 200, 0), ("pictures", 3, 400, 200, 153), ("other", 0, 400, 200, 255)])
        self.assertEqual(len(self.sent[-1].rgb), 400 * 200 * 3)  # whole pixels are left out: at most 512 a side
        self.ctx.flush()
        self.assertEqual(len(self.sent), 3)

    def test_sound_is_an_audio_chunk(self):
        self.ctx._torch = torch
        wave = torch.tensor([[[0.5, -0.5], [0.25, 2.0]], [[1.0, 1.0], [1.0, 1.0]]])
        self.ctx.stream("sound", g.AudioValue(wave, 8000))
        self.ctx.audio_chunk("sound", wave, 8000)
        self.assertEqual(self.sent[0], self.sent[1])
        self.assertEqual((self.sent[0].port, self.sent[0].sample_rate, self.sent[0].channels), ("sound", 8000, 2))
        self.assertEqual(torch.frombuffer(bytearray(self.sent[0].pcm), dtype=torch.float32).tolist(), [0.5, 0.25, -0.5, 1.0])

    def test_anything_else_is_refused(self):
        for part in (torch.zeros(1), b"bytes", None):
            with self.assertRaisesRegex(g.Unsupported, "stream takes text, an AudioValue or an ImageValue"):
                self.ctx.stream("image", part)


class MakeWay(unittest.TestCase):
    """The assistant's model and those of runs, on one simulated card."""

    def setUp(self):
        self.m = ModelManager(torch, backend=SimulatedBackend(10 * GB))
        self.ram = 64 * GB
        self.m._available_ram = lambda: self.ram
        self.m.begin_task("gpu")  # no room kept free for the call itself

    def load(self, key: str, size: int, *, assistant: bool):
        self.m.assistant = assistant
        try:
            e = self.m.get(key, load=lambda: torch.nn.Linear(4, 4), bytes_hint=size, label=key)
            with self.m.use(e):
                pass
        finally:
            self.m.assistant = False
        return e

    def tiers(self) -> dict[str, tuple[str, bool]]:
        return {e.key: (e.tier, e.assistant) for e in self.m.state().entries}

    def test_its_model_leaves_the_card_and_stays_in_ram_while_enough_is_free(self):
        self.load("run", 2 * GB, assistant=False)
        self.load("helper", 6 * GB, assistant=True)
        self.m.yield_card(8 * GB)
        self.assertEqual(self.tiers(), {"run": ("gpu", False), "helper": ("cpu", True)})
        self.load("helper", 6 * GB, assistant=True)
        self.ram = 13 * GB  # 7 would be left beside it
        self.m.yield_card(8 * GB)
        self.assertEqual(self.tiers(), {"run": ("gpu", False), "helper": ("mmap", True)})
        self.assertEqual(self.load("helper", 6 * GB, assistant=True).tier, "gpu")  # read again

    def test_in_ram_already_it_goes_to_its_file_when_ram_gets_short(self):
        self.load("helper", 6 * GB, assistant=True)
        self.m.yield_card(8 * GB)
        self.ram = 9 * GB
        self.m.yield_card(8 * GB)  # counted already: 9 stay beside it
        self.assertEqual(self.tiers()["helper"][0], "cpu")
        self.m.yield_card(10 * GB)
        self.assertEqual(self.tiers()["helper"][0], "mmap")

    def test_it_is_the_first_to_make_room_on_the_card_and_in_ram(self):
        self.load("run", 4 * GB, assistant=False)
        self.load("helper", 5 * GB, assistant=True)  # used last, and still the first to go
        self.load("run 2", 3 * GB, assistant=False)
        self.assertEqual(self.tiers(), {"run": ("gpu", False), "helper": ("cpu", True), "run 2": ("gpu", False)})
        self.m.free_vram("offload", None)
        self.m.ram_budget = 8 * GB
        self.m.trim(0)
        self.assertEqual(self.tiers(), {"run": ("cpu", False), "helper": ("mmap", True), "run 2": ("cpu", False)})

    def test_a_model_that_cannot_be_in_ram_is_not_read_at_all(self):
        """16 GB of RAM and a 17 GB model: the step is told there is not enough memory; the system does not end the worker."""
        loaded: list[str] = []

        def get(key: str, size: int):
            self.m.assistant = True
            try:
                return self.m.get(key, load=lambda: loaded.append(key) or torch.nn.Linear(4, 4), bytes_hint=size, label=key)
            finally:
                self.m.assistant = False

        self.m.ram_budget = 9 * GB
        with self.assertRaisesRegex(ModelOutOfMemory, "big .* does not fit the 9000 MB of RAM that models may take"):
            get("big", 17 * GB)
        self.m.ram_budget, self.ram = None, 12 * GB
        with self.assertRaisesRegex(ModelOutOfMemory, "big .* does not fit the 12000 MB of RAM available"):
            get("big", 17 * GB)
        self.assertEqual((loaded, self.tiers()), ([], {}))
        self.load("run", 4 * GB, assistant=False)
        self.m.free_vram("offload", None)  # an idle model of a run in RAM goes to its file first
        move = self.m._move

        def gives_back(e, tier, reason):
            move(e, tier, reason)
            self.ram += e.bytes

        self.m._move = gives_back
        get("small", 14 * GB)
        self.assertEqual((loaded, self.tiers()), (["small"], {"run": ("mmap", False), "small": ("cpu", True)}))
        self.m.offload("small", "mmap")
        self.ram = 10 * GB
        with self.assertRaisesRegex(ModelOutOfMemory, "small .* does not fit the 10000 MB of RAM available"):
            get("small", 14 * GB)  # nor read again from its file
        self.assertEqual((loaded, self.tiers()), (["small"], {"run": ("mmap", False), "small": ("mmap", True)}))

    def test_a_model_belongs_to_who_used_it_last(self):
        self.load("shared", GB, assistant=True)
        self.load("shared", GB, assistant=False)
        self.m.yield_card(8 * GB)
        self.assertEqual(self.tiers(), {"shared": ("gpu", False)})

    def test_a_call_marks_its_models_also_when_memory_is_set_up_inside_it(self):
        sent: list[object] = []

        def step(ctx, *, fail=False):
            ctx.models.begin_task("auto")  # as the core pack's memory override does
            e = ctx.models.get("helper", load=lambda: torch.nn.Linear(4, 4), bytes_hint=GB, label="helper")
            with ctx.models.use(e):
                if fail:
                    raise RuntimeError("broken")
            return {}

        settings = SimpleNamespace(memory_mode="auto", device_index=0, preview_method="none")
        ex = Executor(worker_id="w", send=sent.append, plugins=SimpleNamespace(failed={}, function=lambda _p, _e: step), store=SimpleNamespace(sizes=lambda _ids: []), models=self.m,
                      settings=settings, dirs=SimpleNamespace(temp="", cache="", outputs=""), torch=torch)
        for task, (params, end) in enumerate((({}, p.WorkerDone), ({"fail": True}, p.WorkerFailed))):
            ex.call(p.Call(task=task, plugin="t", entry="t:step", params=params), threading.Event())
            self.assertIsInstance(sent[-1], end, sent[-1])
            self.assertEqual(self.tiers(), {"helper": ("gpu", True)})
            self.assertFalse(self.m.assistant)
            self.assertEqual([e.pins for e in self.m._entries.values()], [0])


if __name__ == "__main__":
    unittest.main()
