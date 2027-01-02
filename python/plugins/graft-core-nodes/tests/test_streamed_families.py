"""Every family on a card with too little memory: every block of every model streamed, on tiny networks and a stand-in card (CPU).

A block's weights are on the card during the block's own call alone, so a part of it or one of its weights used anywhere else stops a
small card ("Expected all tensors to be on the same device") and goes unseen on a large one. `graft_core_dev.streamed` runs what the nodes
run and sees every such use. A new loader or a new node that loads a model fails here until a harness or a case runs its network.

Only runs are compared here (the streamed result with the whole model's, bit for bit), so every call computes in fp32 (`graft_core_dev.half`):
on a processor without AVX-512 bf16 is up to 25 times slower. One small network runs in real bf16 below.

The CI shares the work among several jobs (GRAFT_STREAMED_SHARD="2/4", see `streamed.share`), each of which writes the loaders it ran a model
with to GRAFT_STREAMED_RAN; a job after them checks that all of them together left none out (`python -m graft_core_dev.streamed coverage`)."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path

import torch

from graft_core_dev import heap, streamed
from graft_core_dev.checks import stream_devices
from graft_core_dev.half import compute_in_full, in_half
from graft_core_dev.own_process import own_process
from graft_core_dev.tiny import chain, legacy

SHARD = os.environ.get("GRAFT_STREAMED_SHARD")
MINE = streamed.share(SHARD) if SHARD else None  # None: all of it


def mine(unit: str) -> bool:
    return MINE is None or unit in MINE


def setUpModule() -> None:
    # The audio VAEs need them; more than 4 only wait for each other. Two shares side by side have half each (OMP_NUM_THREADS).
    torch.set_num_threads(min(4, int(os.environ.get("OMP_NUM_THREADS") or os.cpu_count() or 1)))
    logging.getLogger("graft").setLevel(logging.ERROR)
    compute_in_full()  # only this process: the file has one of its own
    heap.steady()  # blocks of a MB and more go back to the system when freed (graft_core_dev/heap.py)
    chain.host_for(legacy.PLUGIN)  # the core pack first, as a worker loads it


def tearDownModule() -> None:
    if path := os.environ.get("GRAFT_STREAMED_RAN"):
        Path(path).write_text(json.dumps(sorted(streamed.RAN)), encoding="utf-8")


@unittest.skipIf(os.environ.get("GRAFT_STREAMED_APART"), "this run leaves it to jobs of their own (.github/workflows/checks.yml)")
@unittest.skipIf(sys.platform == "win32", "nothing here depends on the system, and it takes a quarter of an hour on the Windows runner")
class EveryBlockWaits(unittest.TestCase):
    maxDiff = None

    def test_every_family_gives_the_whole_models_result(self):
        import resource  # Windows has none, and this does not run there

        for name in streamed.harnesses():
            if not mine(name):
                continue
            seen: list[str] = []
            started = time.monotonic()
            with self.subTest(family=name):
                self.assertEqual(streamed.problems(name, seen=seen), [])
                self.assertTrue(seen, "nothing was streamed")
            # What a slow runner spends it on, and the most memory so far: two shares side by side have 16 GB.
            most = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20)
            print(f"  {name}: {time.monotonic() - started:.0f} s, {most:.1f} GB at most", file=sys.stderr, flush=True)
        if MINE is None:  # with shares, the job after them looks at what all of them ran
            for what in streamed.uncovered(streamed.RAN):
                with self.subTest(loads=what):
                    self.fail("no run above loads a model with it: give its network a harness, or a case that graft_core_dev/streamed.py names for it")

    def test_every_other_network_gives_the_whole_models_result(self):
        cases = streamed.cases()
        for name, run in cases.items() if mine("cases") else ():
            with self.subTest(network=name):
                self.assertEqual(streamed.case_problems(name, run), [])
        for what, names in streamed.BESIDE.items():
            for name in names if isinstance(names, tuple) else ():
                with self.subTest(loads=what):
                    self.assertIn(name, cases)

    @unittest.skipUnless(mine("bfloat16"), "another job's")
    def test_one_small_network_streams_in_real_bfloat16(self):
        # The weights stay bf16 in the runs above and a block's copy to the card and back is the same; this one also computes as PyTorch does.
        with in_half():
            self.assertEqual(streamed.problems("sdxl", seen=(seen := [])), [])
        self.assertTrue(seen, "nothing was streamed")

    @unittest.skipUnless(mine("encoders"), "another job's")
    def test_encoders_language_models_and_vaes_give_the_whole_models_result(self):
        self.assertEqual(stream_devices.check(), [])



@unittest.skipIf(heap.mapped() is None, "glibc's own setting")
class SteadyHeap(unittest.TestCase):
    """The many maps of a few MB of tiny networks on full-size frames stayed in glibc's heap, fragmented, until Kandinsky VSR's
    decode held 15 GB and stopped the CI runner (graft_core_dev/heap.py). Each run in a new process: this one's heap is not new."""

    PROBE = """if True:
        import ctypes, sys
        from graft_core_dev import heap
        libc = ctypes.CDLL(None)
        libc.malloc.argtypes, libc.malloc.restype, libc.free.argtypes = [ctypes.c_size_t], ctypes.c_void_p, [ctypes.c_void_p]
        if sys.argv[1] == "steady":
            heap.steady()
        libc.free(libc.malloc(30 << 20))  # glibc's moving threshold rises to 30 MB here
        before = heap.mapped()
        block = libc.malloc(4 << 20)
        print(heap.mapped() - before)
    """

    def mapped(self, how: str) -> int:
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
        return int(subprocess.run([sys.executable, "-c", self.PROBE, how], env=env, capture_output=True, text=True, check=True).stdout)

    def test_a_block_of_a_few_mb_is_mapped_of_its_own_after_a_larger_one_was_freed(self):
        self.assertLess(self.mapped("glibc"), 4 << 20)  # glibc's own threshold: the block comes from the heap
        self.assertGreaterEqual(self.mapped("steady"), 4 << 20)

load_tests = own_process(__file__)

if __name__ == "__main__":
    unittest.main()
