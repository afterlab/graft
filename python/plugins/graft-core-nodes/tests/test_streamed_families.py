"""Every family on a card with too little memory: every block of every model streamed, on tiny networks and a stand-in card (CPU).

A block's weights are on the card during the block's own call alone, so a part of it or one of its weights used anywhere else stops a
small card ("Expected all tensors to be on the same device") and goes unseen on a large one. `graft_core_dev.streamed` runs what the nodes
run and sees every such use. A new loader or a new node that loads a model fails here until a harness or a case runs its network."""

from __future__ import annotations

import logging
import os
import sys
import unittest
from pathlib import Path

import torch

from graft_core_dev import streamed
from graft_core_dev.half import compute_in_full, in_half
from graft_core_dev.own_process import own_process
from graft_core_dev.tiny import chain, legacy

REPO = Path(__file__).resolve().parents[4]


# What the class below skips is not run in processes beside it either.
RUNS = not os.environ.get("GRAFT_STREAMED_APART") and sys.platform != "win32"
APART: streamed.Apart | None = None


def setUpModule() -> None:
    global APART
    logging.getLogger("graft").setLevel(logging.ERROR)
    compute_in_full()  # only this process: the file has one of its own. Every result is compared with the whole model's, not with numbers
    chain.host_for(legacy.PLUGIN)  # the core pack first, as a worker loads it
    if RUNS:
        APART = streamed.Apart(streamed.harnesses(), streamed.cases())


def tearDownModule() -> None:
    if APART:
        APART.close()


@unittest.skipIf(os.environ.get("GRAFT_STREAMED_APART"), "this run leaves it to a job of its own (.github/workflows/checks.yml)")
@unittest.skipIf(sys.platform == "win32", "nothing here depends on the system, and it takes a quarter of an hour on the Windows runner")
class EveryBlockWaits(unittest.TestCase):
    maxDiff = None

    def test_every_family_gives_the_whole_models_result(self):
        for name, found, seen, seconds in APART.results("family"):
            with self.subTest(family=name):
                self.assertEqual(found, [])
                self.assertTrue(seen, "nothing was streamed")
            print(f"  {name}: {seconds:.0f} s", file=sys.stderr, flush=True)  # what a slow runner spends it on
        files = {p.relative_to(REPO / "python/plugins").as_posix() for p in REPO.glob("python/plugins/*/src/**/*.py")
                 if "ctx.models.get(" in p.read_text(encoding="utf-8")}
        for what in sorted((files | set(streamed.packs_loaders())) - streamed.RAN):
            with self.subTest(loads=what):
                self.assertTrue(what in streamed.BESIDE, "no run above loads a model with it: give its network a harness, or a case that "
                                                         "graft_core_dev/streamed.py names for it")

    def test_every_other_network_gives_the_whole_models_result(self):
        cases = streamed.cases()
        for name, found, _seen, seconds in APART.results("case"):
            with self.subTest(network=name):
                self.assertEqual(found, [])
            print(f"  {name}: {seconds:.0f} s", file=sys.stderr, flush=True)
        for what, names in streamed.BESIDE.items():
            for name in names if isinstance(names, tuple) else ():
                with self.subTest(loads=what):
                    self.assertIn(name, cases)

    def test_one_small_network_streams_in_real_bfloat16(self):
        # Everything above computes in fp32 (a slow runner takes up to 25 times longer in bf16); the weights stay bf16 and a block's copy to the card
        # and back is the same. This one runs a whole family with the types computing as PyTorch does.
        with in_half():
            self.assertEqual(streamed.problems("sdxl", seen=(seen := [])), [])
        self.assertTrue(seen, "nothing was streamed")

    def test_encoders_language_models_and_vaes_give_the_whole_models_result(self):
        (name, found, _seen, seconds), = APART.results("devices")
        self.assertEqual(found, [])
        print(f"  {name}: {seconds:.0f} s", file=sys.stderr, flush=True)


load_tests = own_process(__file__)

if __name__ == "__main__":
    unittest.main()
