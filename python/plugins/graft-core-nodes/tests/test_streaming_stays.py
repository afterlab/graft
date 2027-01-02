"""A streamed model stays on the card between runs: nothing is uploaded, restored or merged again while nothing changes."""

from __future__ import annotations

import gc
import logging
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import graft as g
import torch
from graft_core.loading.quant import CastLinear
from graft_core.loras import apply, engine
from graft_core.loras.adapters import Adapter
from graft_core.loras.mapping import Placement, Planned
from graft_core.loras.targets import Target
from graft_core_dev.tiny.fake_cuda import CARD, FakeCuda
from graft_core_dev.tiny.stream_check import BLOCKS, DIM, load, shapes
from graft_core_dev.tiny.writers import seeded, write_safetensors
from graft_worker.models import ModelManager, SimulatedBackend, offload

GB = 10**9
RANK = 16
BLOCK = 2 * DIM * DIM * 4  # bytes of a block's two weights
HALF = (torch.float16, torch.bfloat16)


def planned(seed: int = 7, *, blocks: int = BLOCKS, dtype: torch.dtype = torch.float32, kind: str = "lora", bias: bool = True) -> list[Planned]:
    """A LoRA on both weights of every block, with a change of one bias in each (a tensor outside the packed blocks)."""
    gen, out = torch.Generator().manual_seed(seed), []
    for i in range(blocks):
        for n in "ab":
            if kind == "diff":
                tensors = {"diff": torch.randn(DIM, DIM, generator=gen) * 0.01}
            else:
                tensors = {"lora_down.weight": (torch.randn(RANK, DIM, generator=gen) * 0.02).to(dtype),
                           "lora_up.weight": (torch.randn(DIM, RANK, generator=gen) * 0.02).to(dtype), "alpha": torch.tensor(8.0)}
            if bias and n == "a":
                tensors["diff_b"] = torch.randn(DIM, generator=gen) * 0.01
            out.append(Planned(f"b{i}{n}", Adapter(kind, tensors), [Placement(Target("unet", f"blocks.{i}.{n}", (DIM, DIM)), None)]))
    return out


def lora(strength: float = 1.0, name: str = "one", *, side: bool = False, bake: bool = False, **kw) -> apply.Patch:
    how = "side" if side else "bake" if bake else "auto"
    return apply.Patch((name, strength, how), planned(7 if name == "one" else 8, **kw), strength, side, bake)


class Bench:
    """The toy of 40 blocks as a model of `size` bytes on a simulated card; what its weights cost is counted in real bytes."""

    def __init__(self, path: Path, size: float = 12.5 * GB, card: float = 16 * GB):
        real = sum(p.numel() * p.element_size() for p in load(path).parameters())
        self.scale = size / real
        self.patches: list[apply.Patch] = []
        self.streamers: list[offload.BlockStreamer] = []
        self.m = ModelManager(torch, backend=SimulatedBackend(int(card)))

        def install(*a, **k):
            self.streamers.append(offload.install(*a, nbytes=lambda t: int(t.numel() * t.element_size() * self.scale), **k))
            return self.streamers[-1]

        self.m.group_offload_hook = install
        self.entry = self.m.get("dit", load=lambda: load(path), bytes_hint=int(size), label="dit")
        self.ctx = SimpleNamespace(models=self.m, memory_mode="auto", oom_retry=False, log=logging.getLogger("x"), device=torch.device("cpu"))
        self.handle = g.ModelHandle(descriptor={"key": "dit", "name": "dit", "arch": "no family"}, key="dit", arch="no family")
        self.x = torch.randn(2, DIM, generator=torch.Generator().manual_seed(1))

    @property
    def block(self) -> int:
        return int(BLOCK * self.scale)

    def run(self, *patches: apply.Patch, activation: float = 4 * GB, steps: int = 2) -> torch.Tensor:
        with torch.inference_mode(), mock.patch.object(engine, "_patches", lambda _h, _c: list(patches)), \
                engine.use_model(self.ctx, self.handle, activation=int(activation)) as e:
            for _ in range(steps):
                out = e.module(self.x)
            return out.clone()

    def resident(self) -> set[int]:
        return {b.index for b in self.entry.hooks.blocks if b.resident}

    def read(self) -> int:
        """Bytes of blocks that came to the card to stay there, by all streamers."""
        return sum(s.stats["file_bytes"] + s.stats["copied_bytes"] - s.stats["uploads"] * BLOCK for s in self.streamers)

    def decode(self, need: float) -> None:
        """Another model's call, which needs `need` bytes beside it."""
        vae = self.m.get("vae", load=lambda: torch.nn.Linear(4, 4), bytes_hint=1000, label="vae")
        with self.m.use(vae, workspace=int(need)):
            self.free = self.m.backend.free(self.m._gpu_used())

    def in_ram(self, files: offload.FileMap) -> int:
        """Bytes of the model that are not the file's own pages any more (the patched biases are too small to be told apart)."""
        tensors = {t.data_ptr(): t for b in self.entry.hooks.blocks for _r, t in b.refs} if self.entry.hooks is not None else {}
        tensors.update({p.data.data_ptr(): p.data for n, p in self.entry.module.named_parameters()
                        if p.numel() * 4 >= offload.SMALL and self.entry.hooks is None})
        return sum(t.numel() * t.element_size() for t in tensors.values() if files.locate(t) is None)


class Count:
    """What `sync` and the steps write into weights: bytes put back to the original, merged by `sync`, and patched on arrival."""

    def __init__(self, bench: Bench):
        self.restored = self.merged = self.arrived = 0
        self.step = False
        back, write, forward = apply._put_back, apply._write, bench.entry.module.forward

        def put_back(module, name, orig, managed):
            if getattr(module, name).data_ptr() != orig.data_ptr():
                self.restored += orig.numel() * orig.element_size()
            back(module, name, orig, managed)

        def written(t, *a, **k):
            n = t.numel() * t.element_size()
            self.arrived, self.merged = self.arrived + n * self.step, self.merged + n * (not self.step)
            write(t, *a, **k)

        def called(*a):
            self.step = True
            try:
                return forward(*a)
            finally:
                self.step = False

        self.patches = [mock.patch.object(apply, "_put_back", put_back), mock.patch.object(apply, "_write", written),
                        mock.patch.object(bench.entry.module, "forward", called)]

    def __enter__(self) -> "Count":
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *_exc) -> None:
        for p in self.patches:
            p.stop()


class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.path = Path(cls.dir.name) / "toy.safetensors"
        write_safetensors(cls.path, seeded(shapes(), 1))

    @classmethod
    def tearDownClass(cls):
        gc.collect()  # Windows does not delete a file that is still mapped
        cls.dir.cleanup()

    def in_ram(self, b: Bench, want: int) -> None:
        self.assertEqual(b.in_ram(offload.FileMap()), want)

    def fresh(self, *patches: apply.Patch, like: Bench | None = None) -> torch.Tensor:
        """The result of a model that was just loaded, with the same resident blocks where `like` streams."""
        module = load(self.path)
        hooks = None
        if like is not None and like.entry.hooks is not None:
            hooks = offload.install(torch, module, "cpu", available=0)
            hooks._set_plan(sorted(like.resident()), len(like.entry.hooks.dev_slots))
        with torch.inference_mode():
            apply.sync(module, {"unet": module}, list(patches), "fresh", hooks=hooks, host_copies=offload.host_copies)
            out = module(torch.randn(2, DIM, generator=torch.Generator().manual_seed(1))).clone()
        if hooks is not None:
            hooks.remove()
        return out


class Stays(Case):
    """Whole or streamed is decided before anything leaves the card."""

    def test_four_runs_have_one_streamer_and_upload_the_resident_blocks_once(self):
        b = Bench(self.path)
        outs = [b.run() for _ in range(4)]
        self.assertEqual(len(b.streamers), 1)
        self.assertGreater(len(b.resident()), 25)
        self.assertEqual(b.read(), len(b.resident()) * BLOCK)
        for out in outs:
            self.assertTrue(torch.equal(out, self.fresh()))

    def test_idle_models_stay_beside_a_model_that_streams(self):
        """A small one that the plan has room for is not sent away for the whole size of the other."""
        b = Bench(self.path, size=11.5 * GB)
        b.run()
        streamer = b.entry.hooks
        for _ in range(3):
            b.run()
        self.assertIs(b.entry.hooks, streamer)
        self.assertEqual(len(b.streamers), 1)

    def test_a_model_that_fits_whole_now_becomes_whole(self):
        b = Bench(self.path)
        want = b.run()
        self.assertIsNotNone(b.entry.hooks)
        other = b.m.get("other", load=lambda: torch.nn.Linear(4, 4), bytes_hint=GB, label="other")
        with b.m.use(other):
            pass
        self.assertTrue(torch.equal(b.run(activation=1 * GB), want))
        self.assertEqual((b.entry.tier, b.entry.hooks), ("gpu", None))

    def test_a_model_beside_it_in_the_call_does_not_take_its_place(self):
        """One of the call is placed whole, one streams: an older idle model leaves, no block of the call's own does."""
        b = Bench(self.path, size=10 * GB, card=24 * GB)
        b.handle.descriptor["budget_gb"] = 8
        beside = b.m.get("control", load=lambda: torch.nn.Linear(4, 4), bytes_hint=5 * GB, label="control")
        old = b.m.get("old", load=lambda: torch.nn.Linear(4, 4), bytes_hint=11 * GB, label="old")
        b.run(activation=0)
        streamer, full = b.entry.hooks, b.resident()
        with b.m.use(old, workspace=1):
            pass
        self.assertEqual((old.tier, beside.tier), ("gpu", "cpu"))
        with mock.patch.object(engine, "_patches", lambda _h, _c: []), engine.use_model(b.ctx, b.handle, joined=[beside]):
            self.assertEqual((old.tier, beside.tier), ("cpu", "gpu"))
        self.assertIs(b.entry.hooks, streamer)
        self.assertEqual(b.resident(), full)

    def test_room_is_still_made_for_a_model_that_is_placed_whole(self):
        b = Bench(self.path, size=10 * GB)
        old = b.m.get("old", load=lambda: torch.nn.Linear(4, 4), bytes_hint=5 * GB, label="old")
        b.m.begin_task("gpu")
        b.ctx.memory_mode = "gpu"
        with b.m.use(old):
            pass
        b.run(activation=0)
        self.assertEqual((old.tier, b.entry.tier), ("cpu", "gpu"))


class GivesBack(Case):
    """Another call that needs room takes what is missing, in whole blocks."""

    def missing(self, b: Bench, blocks: float) -> float:
        return b.m.backend.free(b.m._gpu_used()) + blocks * b.block

    def test_one_block_is_taken_and_the_next_call_uploads_no_other(self):
        b = Bench(self.path)
        want = b.run()
        full, read = b.resident(), b.read()
        need = self.missing(b, 0.9)
        b.decode(need)
        self.assertIsNotNone(b.entry.hooks)
        self.assertGreaterEqual(b.free, int(need))
        self.assertEqual(len(full - b.resident()), 1)
        self.assertTrue(torch.equal(b.run(), want))
        self.assertEqual(len(b.streamers), 1)
        self.assertEqual(b.read(), read)  # there is room for one block more, not for two: it stays as it is
        b.decode(need)
        self.assertEqual(len(full - b.resident()), 1)

    def test_it_grows_back_when_there_is_room_for_two(self):
        b = Bench(self.path)
        want = b.run()
        full, read = b.resident(), b.read()
        b.decode(self.missing(b, 2.5))
        self.assertEqual(len(full - b.resident()), 3)
        self.assertTrue(torch.equal(b.run(), want))
        self.assertEqual(b.resident(), full)
        self.assertEqual(b.read(), read + 3 * BLOCK)

    def test_a_call_that_needs_all_of_it_gets_all_of_it(self):
        b = Bench(self.path)
        want = b.run()
        b.decode(15.99 * GB)
        self.assertIsNone(b.entry.hooks)
        self.assertEqual(b.m._gpu_used(), 1000)
        self.assertTrue(torch.equal(b.run(), want))

    def test_idle_whole_models_go_first(self):
        b = Bench(self.path)
        b.run()
        full = b.resident()
        whole = b.m.get("text", load=lambda: torch.nn.Linear(4, 4), bytes_hint=GB, label="text")
        with b.m.use(whole, workspace=1):
            pass
        self.assertEqual(whole.tier, "gpu")
        b.decode(self.missing(b, 0.9))
        self.assertEqual(whole.tier, "cpu")
        self.assertEqual(b.resident(), full)

    def test_a_shrink_that_runs_out_of_memory_takes_the_streaming_off(self):
        b = Bench(self.path)
        want = b.run()
        with mock.patch.object(b.entry.hooks, "_set_plan", side_effect=torch.OutOfMemoryError("CUDA out of memory.")):
            b.decode(self.missing(b, 0.9))
        self.assertIsNone(b.entry.hooks)
        self.assertTrue(torch.equal(b.run(), want))

    def test_the_plan_keeps_the_blocks_that_are_there(self):
        sizes = [3, 1, 1, 3, 1, 1, 3, 1]
        now = frozenset(offload.plan(sizes, 0, 0, 12)[0])
        for available in range(3, 14):
            resident, slots = offload.plan(sizes, 0, 0, available, 2, now)
            if available < 12:
                self.assertLessEqual(set(resident), now | set(resident))
            self.assertLessEqual(sum(sizes[i] for i in resident) + slots * 3, max(available, 3))


class KeepsPatches(Case):
    def test_nothing_is_merged_again_while_nothing_changes(self):
        b = Bench(self.path)
        want = b.run(lora())
        read = b.read()
        for _ in range(3):
            with Count(b) as n:
                self.assertTrue(torch.equal(b.run(lora()), want))
            self.assertEqual((n.restored, n.merged), (0, 0))
        self.assertEqual(b.read(), read)
        self.in_ram(b, 0)
        self.assertTrue(torch.equal(want, self.fresh(lora(), like=b)))

    def test_after_a_shrink_only_the_blocks_that_moved_are_patched(self):
        b = Bench(self.path)
        want = b.run(lora())
        full = b.resident()
        b.decode(b.m.backend.free(b.m._gpu_used()) + 2.5 * b.block)
        self.assertEqual(len(full - b.resident()), 3)
        self.in_ram(b, 0)
        with Count(b) as n:
            self.assertTrue(torch.equal(b.run(lora()), want))  # the three blocks are back
        self.assertEqual(n.merged, 3 * BLOCK)
        self.assertLessEqual(n.restored, 3 * 2 * DIM * 4)  # their biases, which had stayed
        b.decode(b.m.backend.free(b.m._gpu_used()) + 0.9 * b.block)
        with Count(b) as n:
            self.assertTrue(torch.equal(b.run(lora()), want))  # one block streams now: it is patched as it arrives
        self.assertEqual(n.merged, 0)
        self.assertEqual(n.arrived, 2 * (BLOCKS - len(b.resident())) * BLOCK)

    def test_a_block_that_left_and_came_back_has_its_patch(self):
        """The plan is the same as at the last run then."""
        b = Bench(self.path)
        want = b.run(lora())
        s, full = b.entry.hooks, b.resident()
        self.assertTrue(s.shrink(int(2.9 * b.block)))
        s.replan(s._planned_bytes(full, len(s.dev_slots)) + s.scratch)
        self.assertEqual(b.resident(), full)
        with Count(b) as n:
            self.assertTrue(torch.equal(b.run(lora()), want))
        self.assertEqual(n.merged, 3 * BLOCK)

    def test_the_streamer_taken_off_and_made_again(self):
        b = Bench(self.path)
        want = b.run(lora())
        b.decode(15.99 * GB)
        self.assertIsNone(b.entry.hooks)
        self.in_ram(b, 0)
        base = load(self.path).state_dict()
        for name, t in b.entry.module.state_dict().items():
            self.assertTrue(torch.equal(t, base[name]), name)
        with Count(b) as n:
            self.assertTrue(torch.equal(b.run(lora()), want))
        self.assertEqual(n.restored, 0)
        self.in_ram(b, 0)

    def test_every_change_gives_what_a_fresh_load_gives(self):
        b = Bench(self.path)
        two = lora(0.5, "two", kind="diff", bias=False)
        sets = [(lora(),), (lora(0.5),), (), (lora(), two), (two,), (lora(0.5), two), (lora(0.5),), (lora(side=True),), (lora(),), ()]
        for i, patches in enumerate(sets):
            with self.subTest(i):
                self.assertTrue(torch.equal(b.run(*patches), self.fresh(*patches, like=b)))
                self.in_ram(b, 0)
            if i % 3 == 1:
                b.decode(b.m.backend.free(b.m._gpu_used()) + 1.9 * b.block)
            if i % 3 == 2:
                b.decode(15.99 * GB)
        self.assertEqual(b.entry.module.__dict__[apply.STATE_ATTR].written, {})

    def test_whole_to_streamed_and_back(self):
        """A patch merged into the whole model goes with it into RAM; once it streams the file is its source again."""
        b = Bench(self.path, size=10 * GB)
        for activation in (1 * GB, 6 * GB, 1 * GB, 6 * GB):
            out = b.run(lora(), activation=activation)
            self.assertTrue(torch.equal(out, self.fresh(lora(), like=b)))
            self.assertEqual(b.entry.hooks is None, activation == 1 * GB)
            if b.entry.hooks is not None:
                self.in_ram(b, 0)
        self.assertTrue(torch.equal(b.run(activation=6 * GB), self.fresh()))

    def test_where_no_page_is_known_to_be_the_files(self):
        """Windows and macOS: what belongs to a file is known from when it was opened."""
        with mock.patch.object(offload.sys, "platform", "win32"):
            self.assertFalse(offload.FileMap().enabled)
            b = Bench(self.path, size=10 * GB)
            for activation in (1 * GB, 6 * GB, 1 * GB):
                out = b.run(lora(), activation=activation)
                self.assertTrue(torch.equal(out, self.fresh(lora(), like=b)))
                if b.entry.hooks is not None:
                    self.in_ram(b, 0)
            self.assertTrue(torch.equal(b.run(activation=6 * GB), self.fresh()))
            b.decode(15.99 * GB)
            self.assertIsNone(b.entry.hooks)
            self.in_ram(b, 0)

    def test_a_weight_that_changed_without_a_record_is_kept(self):
        b = Bench(self.path)
        b.run(lora(blocks=10))
        block = b.entry.hooks.blocks[max(b.resident())]
        self.assertGreater(block.index, 10)
        with torch.no_grad():
            block.module.a.weight.add_(0.25)
        changed = block.module.a.weight.detach().clone()
        want = b.run(lora(blocks=10))
        b.decode(15.99 * GB)
        self.assertTrue(torch.equal(block.module.a.weight, changed))
        self.assertTrue(torch.equal(b.run(lora(blocks=10)), want))
        self.in_ram(b, BLOCK // 2)

    def test_running_out_of_memory_while_patching_moved_blocks(self):
        b = Bench(self.path)
        want = b.run(lora())
        write, left = apply._write, [3]

        def short(*a, **k):
            left[0] -= 1
            if left[0] < 0:
                raise torch.OutOfMemoryError("CUDA out of memory.")
            write(*a, **k)

        b.decode(b.m.backend.free(b.m._gpu_used()) + 2.5 * b.block)
        with mock.patch.object(apply, "_write", short), self.assertRaises(torch.OutOfMemoryError):
            b.run(lora())
        self.assertTrue(torch.equal(b.run(lora()), want))
        self.assertTrue(torch.equal(b.run(), self.fresh()))


class Fp8(Case):
    """Baked into resident blocks, beside the layer where they stream."""

    def net(self) -> torch.nn.Module:
        net = load(self.path)
        for block in net.blocks:
            for n in "ab":
                old = getattr(block, n)
                layer = CastLinear(DIM, DIM, True, compute_dtype=torch.float32)
                layer.weight = torch.nn.Parameter(old.weight.to(torch.float8_e4m3fn), requires_grad=False)
                layer.bias = torch.nn.Parameter(old.bias.detach().clone(), requires_grad=False)
                setattr(block, n, layer)
        return net.requires_grad_(False)

    def test_a_bake_follows_the_plan(self):
        x, patch = torch.randn(2, DIM, generator=torch.Generator().manual_seed(1)), lora(bake=True)
        net = self.net()
        self.assertGreaterEqual(DIM * DIM, offload.SMALL)
        with torch.inference_mode():
            s = offload.install(torch, net, "cpu", available=None)
            for blocks in (40, 30, 12, 33, 12):
                s._set_plan(offload.plan([b.size for b in s.blocks], 0, 0, blocks * s.blocks[0].size, 2, s._resident())[0], 0 if blocks == 40 else 3)
                apply.sync(net, {"unet": net}, [patch], "net", hooks=s, host_copies=offload.host_copies)
                other = self.net()
                so = offload.install(torch, other, "cpu", available=0)
                so._set_plan(sorted(s._resident()), len(s.dev_slots))
                apply.sync(other, {"unet": other}, [patch], "net", hooks=so, host_copies=offload.host_copies)
                with self.subTest(blocks):
                    self.assertTrue(torch.equal(net(x), other(x)))
                    state = net.__dict__[apply.STATE_ATTR]
                    self.assertEqual(len(state.beside), 2 * (BLOCKS - len(s._resident())))
                so.remove()
            apply.sync(net, {"unet": net}, [], "net", hooks=s, host_copies=offload.host_copies)
            self.assertTrue(torch.equal(net(x), self.net()(x)))
            s.remove()


class Factors(Case):
    """What a LoRA needs for a block that streams."""

    def steps(self, spare: int | None, patch: apply.Patch, steps: int = 3, half: torch.dtype | None = None) -> tuple[torch.Tensor, list[int], list[bool]]:
        """(the result, how often the factors of each streamed block were fetched, whether each fetch came from page-locked memory)"""
        with FakeCuda(free=0), torch.inference_mode():
            net = load(self.path)
            if half is not None:
                net = net.to(half)
            s = offload.install(torch, net, CARD, available=10 * BLOCK)
            s.spare = spare
            locked = offload.PINNED.used - s.pinned_bytes()  # the ring of whole moves, which stays
            fetched: dict[int, int] = {}
            pinned = []
            ours = {t.data_ptr(): n for n, pl in enumerate(patch.planned) for k, t in pl.adapter.tensors.items() if k == "lora_up.weight"}
            to = FakeCuda._to

            def seen(card, t, where, kwargs):
                n = None if t.is_meta or (where is None or where.type != "cuda") or card.holds(t) else ours.get(t.data_ptr())
                for p in getattr(s, "_packs", ()):
                    if n is None and where is not None and where.type == "cuda" and not card.holds(t) and len(p.tensors) > 1 and t.data_ptr() == p.tensors[1].data_ptr():
                        n = len(ours) + id(p)
                if n is not None and seen.on:
                    fetched[n] = fetched.get(n, 0) + 1
                    pinned.append(n not in ours.values())
                return to(card, t, where, kwargs)

            seen.on = False
            with mock.patch.object(FakeCuda, "_to", seen):
                apply.sync(net, {"unet": net}, [patch], "net", hooks=s, host_copies=offload.host_copies)
                seen.on = True
                x = torch.randn(2, DIM, generator=torch.Generator().manual_seed(1)).to(half or torch.float32).to(CARD)
                for _ in range(steps):
                    out = net(x)
                out = out.to("cpu")
            self.assertEqual(len(fetched), 2 * sum(not b.resident for b in s.blocks))
            used = offload.PINNED.used
            apply.sync(net, {"unet": net}, [], "net", hooks=s, host_copies=offload.host_copies)
            if spare == 0 and pinned and all(pinned):
                self.assertLess(offload.PINNED.used, used)
            s.remove()
            self.assertEqual(offload.PINNED.used, locked)
        return out, sorted(fetched.values()), pinned

    def setUp(self):
        pinned = mock.patch.object(offload, "PINNED", offload._Pinned())
        pinned.start()
        self.addCleanup(pinned.stop)
        offload.PINNED._cap = 1 << 40

    def test_they_come_once_with_room_and_else_with_their_block(self):
        for half in (None, *HALF):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(half=half, file=dtype):
                    patch = lora(dtype=dtype)
                    want, times, _p = self.steps(None, patch, half=half)
                    self.assertEqual(set(times), {1})
                    roomy, times, _p = self.steps(1 << 30, patch, half=half)
                    self.assertEqual(set(times), {1})
                    tight, times, pinned = self.steps(0, patch, half=half)
                    self.assertEqual((set(times), set(pinned)), ({3}, {True}))
                    plain = self.reference(patch, half)
                    for out in (want, roomy, tight):
                        self.assertTrue(torch.equal(out, plain))

    def reference(self, patch: apply.Patch, half: torch.dtype | None) -> torch.Tensor:
        """The whole model with its LoRA merged on the card, as it always was."""
        with FakeCuda(free=0), torch.inference_mode():
            net = load(self.path)
            if half is not None:
                net = net.to(half)
            offload.to_device(torch, net, CARD)
            for pl in patch.planned:
                target = pl.placements[0].target
                layer, a = net.get_submodule(target.module), pl.adapter
                down, up = a.tensors["lora_down.weight"].float(), a.tensors["lora_up.weight"].float()
                s = patch.strength * 8.0 / RANK
                w = layer.weight.data
                if half is not None:
                    w.add_(((up.to(half) @ down.to(half)) * s).to(CARD))
                else:
                    w.copy_(w + (s * ((up @ down))).to(CARD))
                if "diff_b" in a.tensors:
                    layer.bias.data = (layer.bias.data.float() + a.tensors["diff_b"].to(CARD)).to(layer.bias.dtype)
            x = torch.randn(2, DIM, generator=torch.Generator().manual_seed(1)).to(half or torch.float32).to(CARD)
            return net(x).to("cpu")

    def test_full_precision_only_where_the_merge_computes_in_it(self):
        """A rank 16 LoRA in the file's bf16 takes half the room of its float32 form, in either case."""
        for half, dtype, each in ((torch.bfloat16, torch.float32, 2), (None, torch.bfloat16, 2), (None, torch.float32, 4)):
            with self.subTest(half=half, file=dtype), FakeCuda(free=0), torch.inference_mode():
                net = load(self.path)
                if half is not None:
                    net = net.to(half)
                s = offload.install(torch, net, CARD, available=0)
                apply.sync(net, {"unet": net}, [lora(dtype=dtype)], "net", hooks=s, host_copies=offload.host_copies)
                self.assertEqual(s.beside(), 0)
                net(torch.zeros(1, DIM, dtype=half or torch.float32).to(CARD))
                self.assertEqual(s.beside(), 2 * BLOCKS * 2 * RANK * DIM * each)
                s.remove()

    def test_what_they_take_is_not_taken_from_the_plan_again(self):
        """The bytes they keep on the card belong to the model: the next run plans the same blocks."""
        b = Bench(self.path)
        patch = lora()
        want = b.run(patch)
        full, spare, held = b.resident(), b.entry.hooks.spare, b.entry.hooks.beside()
        self.assertGreater(held, 0)
        self.assertEqual(b.m._gpu_used(), b.entry.hooks._planned_bytes(full, len(b.entry.hooks.dev_slots)) + held)
        self.assertTrue(torch.equal(b.run(patch), want))
        self.assertEqual((b.resident(), b.entry.hooks.spare), (full, spare))
        b.m.trim(b.m.backend.free(b.m._gpu_used()) + 1)
        self.assertEqual((b.resident(), b.entry.hooks.beside()), (full, 0))  # they leave before any block does


if __name__ == "__main__":
    unittest.main()
