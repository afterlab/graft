"""What the worker's values hold, when that memory goes back to the system, and the limits of models kept in RAM.

Run in a worker environment (torch, any build): `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import gc
import os
import sys
import threading
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import graft as g
import torch
from graft_worker import _protocol as p
from graft_worker import ram, sizes, system, values
from graft_worker.models.manager import ModelManager

MB = 1 << 20


def total(value: object) -> int:
    return sum(n for n, _ in sizes.blocks(value).values())


def picture(mb: int) -> g.ImageValue:
    return g.ImageValue(torch.ones(1, mb, 512, 512))  # mb MiB of float32


class Sizes(unittest.TestCase):
    def test_storage_counts_whole_and_once(self):
        base = torch.zeros(4, 512, 512, 1)
        self.assertEqual(total(g.ImageValue(base)), 4 * MB)
        self.assertEqual(total([g.ImageValue(base[:1]), g.ImageValue(base[1:2]), base.numpy()]), 4 * MB)

    def test_values_inside_values(self):
        entry = g.CondEntry(cross_attn=torch.zeros(1, 256, 1024), extras={"pooled": torch.zeros(1, 1024), "pair": (torch.zeros(1024), b"x" * MB)})
        cond = g.ConditioningValue(arch="sdxl", entries=[entry])
        self.assertEqual(total(cond), MB + 4096 + 4096 + MB)

    def test_models_and_files_are_not_results(self):
        class Wrapper:
            def __init__(self):
                self.net = torch.nn.Linear(512, 512)
                self.handle = g.ModelHandle(descriptor={"blob": torch.zeros(MB)}, key="k", arch="sdxl")

        self.assertEqual(total(Wrapper()), 0)
        self.assertEqual(total(g.ModelHandle(descriptor={}, key="k", arch="sdxl")), 0)

    def test_nothing_is_loaded_by_measuring(self):
        class Lazy:
            def __init__(self):
                self._frames = None

            @property
            def frames(self):
                raise AssertionError("measuring must not read the file")

        self.assertEqual(total(Lazy()), 0)

    def test_cycles_and_slots(self):
        class Slotted:
            __slots__ = ("me", "t", "unset")

        v = Slotted()
        v.me, v.t = v, torch.zeros(MB, dtype=torch.uint8)
        self.assertEqual(total(v), MB)


class Store(unittest.TestCase):
    def setUp(self):
        self.store = values.ValueStore()
        self.store.worker_id = "w1"

    def test_shared_storage_has_one_number(self):
        t = torch.zeros(MB, dtype=torch.uint8)
        a, b = self.store.put([t], "Any"), self.store.put([t, torch.zeros(10)], "Any")
        one, two = self.store.sizes([a, b])
        self.assertEqual((one.id, two.id), (a, b))
        self.assertIn(one.parts[0], two.parts)
        self.assertEqual(one.parts[0].bytes, MB)
        self.assertFalse(one.parts[0].vram)
        self.store.release([a])
        self.assertEqual(len(self.store._blocks), 2)
        self.store.release([b])
        self.assertEqual(self.store._blocks, {})

    def test_a_size_is_told_once_and_again_when_it_changed(self):
        clip = {"frames": None}
        vid = self.store.put(clip, "Any")
        self.assertEqual(self.store.sizes([vid]), [])  # holds nothing: nothing to say
        clip["frames"] = torch.zeros(MB, dtype=torch.uint8)
        self.assertEqual([s.parts[0].bytes for s in self.store.sizes([vid])], [MB])
        self.assertEqual(self.store.sizes([vid]), [])
        clip["frames"] = None
        self.assertEqual([s.parts for s in self.store.sizes([vid])], [[]])

    def test_handles_survive_a_release_and_do_not_pile_up(self):
        descriptor = {"key": "unet", "arch": "sdxl"}
        desc = values.encode(g.ModelHandle(descriptor=descriptor, key="unet", arch="sdxl"), "Model<sdxl>", "w1", self.store)
        self.store.release([desc.repr.id])
        self.assertEqual(values.decode(desc, self.store).key, "unet")
        for n in range(3 * values.KEEP_REBUILT):
            self.store.rebuilt("w0", n, descriptor, "Model<sdxl>")
        self.assertEqual(len(self.store._rebuilt), values.KEEP_REBUILT)

    def test_sizes_go_through_the_protocol(self):
        vid = self.store.put(picture(2), "Image")
        stats = p.TaskStats(ms=1, sizes=self.store.sizes([vid]))
        back = p.decode_worker_msg(p.encode_worker_msg(p.WorkerResult(task=1, outputs={}, stats=stats)))
        self.assertEqual(back.stats.sizes, stats.sizes)


@unittest.skipUnless(ram._trim is not None and ram.private_bytes() is not None, "needs glibc")
class GiveBack(unittest.TestCase):
    def test_freed_tensors_leave_the_process(self):
        # Once blocks of this size were freed, glibc takes the next ones from its heap; small ones between them keep the
        # heap from shrinking by itself.
        del (warm := [torch.ones(6 * MB, dtype=torch.uint8) for _ in range(8)])[:]
        store = values.ValueStore()
        ids, keep = [], []
        for _ in range(100):
            ids.append(store.put(torch.ones(5 * MB, dtype=torch.uint8), "Any"))
            keep.append(torch.ones(64 << 10, dtype=torch.uint8))
        full = ram.private_bytes()
        store.release(ids)
        ram.give_back()
        self.assertLess(ram.private_bytes(), full - 400 * MB)

    def test_a_release_on_another_thread_frees_at_once(self):
        store = values.ValueStore()
        vid = store.put(torch.ones(300 * MB, dtype=torch.uint8), "Any")
        full = ram.private_bytes()
        t = threading.Thread(target=lambda: (store.release([vid]), ram.give_back()))
        t.start()
        t.join()
        self.assertLess(ram.private_bytes(), full - 250 * MB)


class Models(unittest.TestCase):
    def manager(self, free: list[int], **kw) -> ModelManager:
        m = ModelManager(None, 0, **kw)
        m._available_ram = lambda: free[0]
        return m

    def load(self, m: ModelManager, key: str, mb: int = 100, **kw):
        return m.get(key, load=lambda: object(), bytes_hint=mb * MB, label=key, **kw)

    def tiers(self, m: ModelManager) -> dict[str, str]:
        return {e.key: e.tier for e in m._entries.values()}

    def test_the_budget_drops_the_least_recently_used(self):
        m = self.manager([0], ram_budget_bytes=250 * MB)
        for k in "ABC":
            self.load(m, k)
        self.assertEqual(self.tiers(m), {"A": "mmap", "B": "cpu", "C": "cpu"})

    def test_low_memory_drops_idle_models_before_the_system_swaps(self):
        free = [1000 * MB]
        m = self.manager(free, ram_keep_free_bytes=500 * MB)
        for k in "ABC":
            self.load(m, k)
        self.assertEqual(set(self.tiers(m).values()), {"cpu"})
        move, free[0] = m._move, 350 * MB

        def gives_back(e, tier, reason):
            move(e, tier, reason)
            free[0] += e.bytes

        m._move = gives_back
        m._enforce_ram()
        self.assertEqual(self.tiers(m), {"A": "mmap", "B": "mmap", "C": "cpu"})

    def test_models_whose_pages_are_the_files_own_stay(self):
        free = [100 * MB]
        m = self.manager(free, ram_keep_free_bytes=500 * MB)
        for k in "ABC":
            m.ram_keep_free = None
            self.load(m, k)
        m.ram_keep_free = 500 * MB
        m._enforce_ram()  # moving A gave nothing back: B and C are left alone
        self.assertEqual(self.tiers(m), {"A": "mmap", "B": "cpu", "C": "cpu"})

    def test_models_in_use_or_kept_loaded_stay(self):
        m = self.manager([0], ram_keep_free_bytes=500 * MB)
        m.ram_keep_free = None
        a, _ = self.load(m, "A"), self.load(m, "B", residency="keep_loaded")
        m.ram_keep_free = 500 * MB
        with m.use(a, device="cpu"):
            m._enforce_ram()
            self.assertEqual(self.tiers(m), {"A": "cpu", "B": "cpu"})


class Machine(unittest.TestCase):
    def test_ram_is_read(self):
        info = system.ram_info()
        self.assertGreater(info.total, 1 << 30)
        self.assertTrue(0 < info.free < info.total, f"{sys.platform}: {info}")


if __name__ == "__main__":
    gc.collect()
    unittest.main()
