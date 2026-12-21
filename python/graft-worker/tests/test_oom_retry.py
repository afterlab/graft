"""A call that runs out of the card's memory: what the next tries keep on the card, and that there are never more than one last one.

The card is simulated (`Card`): models count with the sizes of a real one (50 blocks of 220 MB, as MiniMax H3 at Q4), and a call fails with PyTorch's
own words when its models and what it needs beside them do not fit. The blocks really stream, on the CPU."""

from __future__ import annotations

import os
import threading
import unittest
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import graft as g
import torch
from graft_worker import _protocol as p
from graft_worker.executor import Executor
from graft_worker.models import SimulatedBackend, offload
from graft_worker.models.learned import allocated, asked_for, call_size, free
from graft_worker.models.manager import ModelManager

GB = 1_000_000_000
GIB = 1 << 30
BLOCK = 220_000_000


class Net(torch.nn.Module):
    """One layer outside the stack and fifty in it."""

    def __init__(self, blocks: int = 50):
        super().__init__()
        torch.manual_seed(0)
        self.first = torch.nn.Linear(128, 128, bias=False)
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(128, 128, bias=False) for _ in range(blocks))

    def forward(self, x):
        x = self.first(x)
        for b in self.blocks:
            x = x + torch.tanh(b(x))
        return x


def planned(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size() * (BLOCK / (128 * 128 * 4)))


class Card(SimulatedBackend):
    """25.3 GB, 0.9 of them another program's."""

    def __init__(self, capacity: int = int(25.3 * GB), others: int = int(0.9 * GB)):
        super().__init__(capacity)
        self.others = others

    def free(self, used_by_models: int) -> int:
        return self.capacity() - self.others - used_by_models

    def call(self, manager: ModelManager, need: int, piece: int = int(1.4 * GB)) -> None:
        """A call that takes `need` bytes beside the models, a piece at a time."""
        models, taken = manager._gpu_used(), 0
        while taken < need:
            ask = min(piece, need - taken)
            if models + taken + ask > self.capacity() - self.others:
                raise torch.OutOfMemoryError(f"CUDA out of memory. Tried to allocate {ask / GIB:.2f} GiB. GPU 0 has a total capacity of 23.56 GiB of "
                                             f"which 169.25 MiB is free. Of the allocated memory {(models + taken) / GIB:.2f} GiB is allocated by "
                                             "PyTorch, and 54.21 MiB is reserved by PyTorch but unallocated.")
            taken += ask


class Bench:
    """A manager on a card with one model, and a worker's executor running a sampler-like node on it."""

    def __init__(self, card: Card | None = None, blocks: int = 50):
        self.card = card or Card()
        self.models = ModelManager(torch, backend=self.card)
        self.models.group_offload_hook = lambda t, m, on, off, available: offload.install(t, m, on, off, available, nbytes=planned)
        self.blocks = blocks
        self.need = 0
        self.held: list[int] = []  # bytes of the model on the card, per try
        self.levels: list[str] = []
        self.sent: list = []
        self.cancel = threading.Event()
        self.on_try = lambda: None
        self.x = torch.randn(1, 2, 128)

    def entry(self, key: str = "h3"):
        return self.models.get(key, load=lambda: Net(self.blocks), bytes_hint=BLOCK * (self.blocks + 1), label=key)

    def node(self, ctx, latent, seed=0, steps=3, text=None):
        e = self.entry()
        with ctx.models.use(e):
            self.levels.append("whole" if e.tier == "gpu" else "streamed")
            self.held.append(self.models._gpu_bytes(e))
            self.on_try()
            self.card.call(self.models, self.need)
            return {"out": e.module(self.x)}

    def run(self, shape=(1, 24, 37, 90, 160), *, retry: bool = False, mode: str = "auto", seed: int = 0, tokens: int = 43, fn=None):
        """One task as the engine sends it; what ended it."""
        ports = [{"name": "latent", "ty": "Latent<h3>"}, {"name": "seed", "ty": "Seed", "default": 0}, {"name": "text", "ty": "Any", "optional": True}]
        values = {"latent": g.LatentValue(samples=torch.empty(shape, device="meta"), arch="h3"), "seed": seed, "text": torch.empty(1, tokens, 8)}
        node = SimpleNamespace(node_type="t@1/Sampler", spec={"inputs": ports, "outputs": [], "type_params": []}, fn=fn or self.node)
        ex = Executor(worker_id="w", send=self.sent.append, plugins=SimpleNamespace(by_entry={"e": node}, failed={}), store=SimpleNamespace(next_id=lambda: 0, release=lambda _r: None, sizes=lambda _i: {}),
                      models=self.models, settings=SimpleNamespace(memory_mode=mode, device_index=0, preview_method="none"),
                      dirs=SimpleNamespace(temp="", cache="", outputs=""), torch=torch)
        ex._inputs = lambda _node, _msg: values
        self.sent.clear()
        ex.run(p.Execute(task=1, job="j", node_path="n", node_type="t@1/Sampler", entry="e", inputs={}, want=[], hints=p.ExecHints(oom_retry=retry),
                         preview=p.PreviewSpec(enabled=False, max_side=8, min_interval_ms=100)), self.cancel)
        return self.sent[-1]

    def engine(self, shape=(1, 24, 37, 90, 160), **kw):
        """What the engine does with a node: one retry after an out-of-memory failure."""
        end = self.run(shape, **kw)
        if isinstance(end, p.WorkerFailed) and end.error.kind == "out_of_memory" and not self.cancel.is_set():
            end = self.run(shape, retry=True, **kw)
        return end


class Retry(unittest.TestCase):
    def test_the_retry_holds_clearly_less(self):
        """PF-21: the model whole, 11 GB taken and 1.4 more asked for; the retry streamed with 50 of 50 blocks on the card and failed the same way."""
        b = Bench()
        b.need = 14 * GB
        self.assertIsInstance(b.engine(), p.WorkerResult)
        self.assertEqual(b.levels, ["whole", "streamed"])
        self.assertLessEqual(b.held[1], b.held[0] // 2)
        lesson = next(iter(b.models._lessons.values()))
        self.assertGreater(lesson.need, 12 * GB)  # what the failed try had taken, with the piece it did not get
        self.assertLessEqual(lesson.need, 14 * GB)

    def test_two_models_in_one_call(self):
        """PF-17, RelayVSR on a 12 GB card: a 5 GB network and its decoder; the retry kept all of both."""
        b = Bench(Card(capacity=12288 << 20, others=GB // 2), blocks=22)
        sums = []

        def fn(ctx, **_kw):
            net, vae = b.entry(), b.models.get("vae", load=lambda: Net(2), bytes_hint=3 * BLOCK, label="vae")
            with ctx.models.use(net, vae):
                sums.append(b.models._gpu_used())
                b.card.call(b.models, int(8.7 * GB))
                return {}

        self.assertIsInstance(b.engine(fn=fn), p.WorkerResult)
        self.assertLessEqual(sums[1], sums[0] // 2)
        self.assertIsInstance(b.engine(fn=fn), p.WorkerResult)
        self.assertEqual(len(sums), 3)

    def test_a_last_try_streams_every_block(self):
        b = Bench()
        b.need = 23 * GB  # known only as the card fills up: each try sees more of it
        self.assertIsInstance(b.engine(), p.WorkerResult)
        self.assertEqual(len(b.held), 3)
        self.assertLessEqual(b.held[2], 2 * BLOCK)  # the layer outside the stack and the one block that runs

    def test_no_try_when_nothing_is_left_to_give_up(self):
        b = Bench()
        b.need = 40 * GB
        end = b.engine()
        self.assertEqual(end.error.kind, "out_of_memory")
        self.assertEqual(len(b.held), 3)
        self.assertFalse(b.models.gives_more)
        end = b.engine()  # run again: every block streams at once, so the engine's own retry is the only one
        self.assertEqual(end.error.kind, "out_of_memory")
        self.assertEqual(len(b.held), 5)
        self.assertEqual(set(b.held[2:]), {2 * BLOCK})

    def test_patches_are_told_what_is_spare(self):
        b = Bench()
        e = b.entry()
        with b.models.use(e, workspace=18 * GB):
            first = e.hooks.spare
        self.assertTrue(2 * GB < first < 4 * GB, first)  # the reserve and what is left of a block
        b.need = 22 * GB
        seen = []
        b.on_try = lambda: seen.append(getattr(b.entry().hooks, "spare", None))
        b.engine()
        self.assertEqual(seen[1:], [0] * (len(seen) - 1))  # after running out of memory: nothing

    def test_a_task_without_the_hosts_retry_is_tried_once(self):
        b = Bench()
        b.need = 23 * GB
        self.assertIsInstance(b.run(), p.WorkerFailed)
        self.assertEqual(len(b.held), 1)

    def test_cancel_stops_the_tries(self):
        b = Bench()
        b.need = 23 * GB
        b.run()
        b.on_try = b.cancel.set  # while the host's retry runs
        self.assertIsInstance(b.run(retry=True), p.WorkerCancelled)
        self.assertEqual(len(b.held), 2)

    def test_another_error_is_not_tried_again(self):
        b, tries = Bench(), []

        def fn(ctx, **kw):
            tries.append(1)
            try:
                b.node(ctx, **kw)
            except torch.OutOfMemoryError:
                raise ValueError("no") from None

        b.need = 23 * GB
        self.assertEqual(b.run(retry=True, fn=fn).error.kind, "internal")
        self.assertEqual(len(tries), 1)

    def test_the_hosts_memory_teaches_nothing(self):
        for error in (MemoryError("no host memory"), RuntimeError("[enforce fail at alloc_cpu.cpp:124] DefaultCPUAllocator: can't allocate memory")):
            b = Bench()

            def fn(ctx, error=error, b=b, **_kw):
                with ctx.models.use(b.entry()):
                    raise error

            self.assertEqual(b.run(fn=fn).error.kind, "out_of_memory")
            self.assertEqual(b.models._lessons, {})

    def test_the_result_is_the_same(self):
        want = None
        for need in (0, 14 * GB, 23 * GB):
            b = Bench()
            b.x = torch.arange(256, dtype=torch.float32).reshape(1, 2, 128) / 256
            b.need, got = need, []

            def fn(ctx, b=b, got=got, **kw):
                got.append(b.node(ctx, **kw)["out"])
                return {}

            b.engine(fn=fn)
            want = got[-1] if want is None else want
            self.assertTrue(torch.equal(got[-1], want))


class Session(unittest.TestCase):
    def test_the_second_run_does_not_fail_first(self):
        for need, tries in ((14 * GB, 2), (23 * GB, 3)):
            b = Bench()
            b.need = need
            b.engine()
            self.assertEqual(len(b.held), tries)
            self.assertIsInstance(b.engine(seed=7, tokens=90), p.WorkerResult)  # another seed and prompt: the same size
            self.assertEqual(len(b.held), tries + 1)

    def test_another_size_plans_as_before(self):
        b = Bench()
        b.need = 14 * GB
        b.engine()
        b.need = 5 * GB
        self.assertIsInstance(b.engine((1, 24, 37, 48, 84)), p.WorkerResult)
        self.assertEqual(b.levels[-1], "whole")

    def test_with_more_free_memory_the_model_is_whole_again(self):
        b = Bench(Card(others=11 * GB))
        b.need = 5 * GB
        b.engine()
        self.assertEqual(b.levels[-1], "streamed")
        b.card.others = 0
        b.engine()
        self.assertEqual(b.levels[-1], "whole")

    def test_the_users_mode_stays(self):
        b = Bench()
        b.need = 14 * GB
        self.assertIsInstance(b.run(mode="gpu"), p.WorkerFailed)
        b.need = 1 * GB
        self.assertIsInstance(b.run(mode="gpu"), p.WorkerResult)
        self.assertEqual(b.levels, ["whole", "whole"])

    def test_models_that_fit_plan_as_before(self):
        b = Bench()
        b.need = 8 * GB
        for seed in range(3):
            self.assertIsInstance(b.engine(seed=seed), p.WorkerResult)
        self.assertEqual(b.levels, ["whole"] * 3)
        self.assertEqual(b.models._lessons, {})


class Reading(unittest.TestCase):
    TEXT = ("CUDA out of memory. Tried to allocate 1.34 GiB. GPU 0 has a total capacity of 23.56 GiB of which 169.25 MiB is free. Including non-PyTorch "
            "memory, this process has 22.51 GiB memory in use. Of the allocated memory 21.98 GiB is allocated by PyTorch, and 54.21 MiB is reserved")

    def test_pytorchs_message(self):
        e = torch.OutOfMemoryError(self.TEXT)
        self.assertEqual((asked_for(e), allocated(e)), (int(1.34 * GIB), int(21.98 * GIB)))
        self.assertEqual(free(e), int(169.25 * (1 << 20)))
        self.assertEqual(asked_for(RuntimeError("cuDNN error: ALLOC_FAILED")), 0)

    def test_the_size_of_a_call(self):
        ports = [{"name": "seed", "ty": "Seed"}]
        clip = {"latent": g.LatentValue(samples=torch.zeros(1, 4, 8, 8), arch="a", parts={"audio": torch.zeros(1, 8, 50)}), "seed": 1, "width": 64}

        def size(**kw):
            return call_size("n", ports, {**clip, **kw})

        same = size(seed=2, prompt="a longer prompt", cond=g.ConditioningValue(arch="a", entries=[g.CondEntry(cross_attn=torch.zeros(1, 7, 8))]))
        other = size(seed=2, prompt="short", cond=g.ConditioningValue(arch="a", entries=[g.CondEntry(cross_attn=torch.zeros(1, 9, 8))]))
        self.assertEqual(same, other)
        self.assertEqual(size(), size(seed=3))
        self.assertNotEqual(size(), size(width=128))
        self.assertNotEqual(size(), size(latent=g.LatentValue(samples=torch.zeros(1, 4, 8, 8), arch="a", parts={"audio": torch.zeros(1, 8, 60)})))
        self.assertNotEqual(size(image=g.ImageValue(tensor=torch.zeros(1, 8, 8, 3))), size(image=g.ImageValue(tensor=torch.zeros(1, 16, 8, 3))))

    def test_the_size_of_a_video_still_in_its_file_is_told_without_decoding_it(self):
        class Lazy(g.VideoValue):  # as Load video gives it
            lazy, loaded, fps, width, height = True, False, 24.0, 64, 32

            def __init__(self, frames):
                self.frame_count = frames

            @property
            def frames(self):
                raise AssertionError("the frames were decoded")

            audio = frames

        def size(frames):
            return call_size("n", [], {"video": Lazy(frames)})

        self.assertEqual(size(100_000), size(100_000))
        self.assertNotEqual(size(100_000), size(50))


if __name__ == "__main__":
    unittest.main()
