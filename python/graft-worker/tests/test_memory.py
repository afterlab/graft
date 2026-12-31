"""What the worker's values hold, when that memory goes back to the system, and the limits of models kept in RAM.

Run in a worker environment (torch, any build): `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import gc
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import graft as g
import torch
from graft.memory import is_streamed, mark_streamed
from safetensors.torch import save_file
from graft_worker import _protocol as p
from graft_worker import errors, ram, sizes, system, values
from graft_worker.models import SimulatedBackend, offload
from graft_worker.models.manager import ModelManager, ModelOutOfMemory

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

    def test_a_clip_that_stays_in_its_file_names_the_file(self):
        class Source:
            path = None

        class Clip(g.VideoValue):
            def __init__(self, path):
                self.source = Source()
                self.source.path = path

        with tempfile.TemporaryDirectory() as temp:
            self.store.temp_dir = temp
            inside = os.path.join(temp, "j1", "t3-1.mp4")
            vid = self.store.put([Clip(inside), Path(temp) / "j1" / "t3-2.wav", "/videos/mine.mp4", temp + "-other/x.png"], "Any")
            self.assertEqual([s.files for s in self.store.sizes([vid])], [[inside, os.path.join(temp, "j1", "t3-2.wav")]])
            self.assertEqual(self.store.sizes([vid]), [])  # told once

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


class Net(torch.nn.Module):
    """Two layers outside the stack and four in it, each weight 256 KiB."""

    def __init__(self, layers: int = 4):
        super().__init__()
        torch.manual_seed(0)
        self.first, self.second = torch.nn.Linear(256, 256), torch.nn.Linear(256, 256)
        self.layers = torch.nn.ModuleList(torch.nn.Linear(256, 256) for _ in range(layers))

    def forward(self, x):
        x = self.second(self.first(x))
        for layer in self.layers:
            x = layer(x)
        return x


class FullCard:
    """torch, with room on the device for `room` more allocations."""

    TEXT = "CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has a total capacity of 23.54 GiB of which 8.00 MiB is free."

    def __init__(self, room: int):
        self.room = room

    def __getattr__(self, name):
        return getattr(torch, name)

    def empty(self, *size, device=None, **kw):
        if device is not None:
            self.room -= 1
            if self.room < 0:
                raise torch.OutOfMemoryError(self.TEXT)
        return torch.empty(*size, **kw)


class DroppedModules(unittest.TestCase):
    def test_a_module_moved_by_to_device_is_freed_when_dropped(self):
        """`to_device` remembers the file tensors of a module (to bind them again in `to_host`); a module whose own top-level
        tensors came from a file must still be freed, with its device copies, once nothing else holds it."""
        import weakref

        with tempfile.TemporaryDirectory() as d:
            m = files = mapped = None
            try:
                path = Path(d) / "w.bin"
                n = (offload.SMALL // 4) * 4
                torch.arange(n, dtype=torch.float32).numpy().tofile(path)
                import numpy as np

                mapped = torch.from_numpy(np.memmap(path, dtype=np.float32, mode="r", shape=(n,)))

                class Top(torch.nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.register_buffer("table", mapped)  # a tensor of the top module itself, file-backed
                        self.inner = torch.nn.Linear(4, 4)

                m = Top()
                files = offload.FileMap()
                offload.to_device(torch, m, "cpu", files=files)
                if not files.enabled:
                    self.skipTest("no file-backed tensors on this platform")
                self.assertIn(m, offload._HOST)
                alive = weakref.ref(m)
                del m
                gc.collect()
                self.assertIsNone(alive(), "the module (and its device copies) outlived the model manager's reference")
                self.assertEqual(len(offload._HOST), 0)
            finally:
                # Windows cannot delete a file that is still mapped: let go of the mapping before the folder goes.
                m = files = mapped = None
                gc.collect()


class NothingFits(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(2, 256)
        guard = torch.inference_mode()
        guard.__enter__()
        self.addCleanup(guard.__exit__, None, None, None)

    def test_a_model_that_does_not_fit_keeps_its_weights(self):
        for move in (lambda t, m: offload.install(t, m, "cpu", available=0), lambda t, m: offload.to_device(t, m, "cpu")):
            room = 0
            while True:
                net = Net()
                want = net(self.x)
                try:
                    move(FullCard(room), net)
                    break
                except torch.OutOfMemoryError:
                    self.assertTrue(torch.equal(net(self.x), want), f"other weights after running out at allocation {room}")
                    self.assertFalse(any(m._forward_pre_hooks for m in net.modules()))
                room += 1
            self.assertGreater(room, 2)

    def test_a_card_that_is_full_can_still_be_left(self):
        """After an out-of-memory error there may be no room to compare the copies on the card with what they were."""
        for available in (0, None):  # every block streamed, every block on the card
            net = Net()
            want = net(self.x)
            m = ModelManager(torch, backend=SimulatedBackend(1 << 34))
            e = m.get("flow", load=lambda net=net: net, bytes_hint=1 << 20, label="flow.safetensors")
            e.hooks = offload.install(torch, net, "cpu", available=available)
            with mock.patch.object(offload, "_digest", side_effect=torch.OutOfMemoryError(FullCard.TEXT)):
                m._detach(e)
            self.assertEqual((e.hooks, is_streamed(net), sum(len(x._forward_pre_hooks) for x in net.modules())), (None, False, 0))
            self.assertTrue(torch.equal(net(self.x), want))

    def test_a_move_that_is_stopped_leaves_the_model_as_it_was(self):
        net, at = Net(), 0
        own = [t.data_ptr() for t in net.state_dict().values()]
        while True:
            left = [at]

            def check(left=left) -> None:
                left[0] -= 1
                if left[0] < 0:
                    raise g.Cancelled()

            try:
                offload.to_device(torch, net, "cpu", check=check)
                break
            except g.Cancelled:
                self.assertEqual([t.data_ptr() for t in net.state_dict().values()], own, f"half moved after a stop at tensor {at}")
            at += 1
        self.assertGreater(at, 2)

    def test_the_manager_says_which_model_and_runs_it_once_there_is_room(self):
        m = ModelManager(FullCard(1), backend=SimulatedBackend(1 << 20))
        e = m.get("enc", load=Net, bytes_hint=1 << 30, label="encoder.safetensors")
        want = e.module(self.x)
        with self.assertRaises(ModelOutOfMemory) as caught, m.use(e):
            pass
        self.assertIn("encoder.safetensors does not fit the free memory of the graphics card", str(caught.exception))
        self.assertEqual(errors.error_info(caught.exception).kind, "out_of_memory")
        m._torch = torch
        with m.use(e):
            self.assertIn("plan for 0 MB", e.hooks.describe())
            self.assertTrue(torch.equal(e.module(self.x), want))

    def test_a_model_that_was_streamed_runs_whole_once_it_fits(self):
        """What it held while it was streamed is not in its own way."""
        m = ModelManager(torch, backend=SimulatedBackend(10 << 30))
        e = m.get("flow", load=Net, bytes_hint=7 << 30, label="flow.safetensors")

        class Hooks:
            removable = True

            def device_bytes(self) -> int:
                return 5 << 30

            def remove(self) -> bool:
                return True

            def describe(self) -> str:
                return "half of it"

        m.group_offload_hook = lambda *_a, **_k: Hooks()
        with m.use(e, workspace=4 << 30):
            self.assertEqual(m._gpu_used(), 5 << 30)
        self.assertTrue(m.fits(1 << 30, e))
        with m.use(e, workspace=1 << 30):
            self.assertEqual((e.tier, e.hooks), ("gpu", None))

    def test_the_retry_of_a_task_without_models_finds_the_card_empty(self):
        m = ModelManager(torch, backend=SimulatedBackend(1 << 34))
        e = m.get("flow", load=Net, bytes_hint=1 << 20, label="flow.safetensors")
        with m.use(e):
            pass
        self.assertEqual(e.tier, "gpu")
        m.begin_task("auto")
        self.assertEqual(e.tier, "gpu")
        m.begin_task("auto", escalate=True)
        self.assertEqual(e.tier, "cpu")

    def test_the_message_names_other_programs_on_the_card(self):
        raw, ours = torch.OutOfMemoryError(FullCard.TEXT), ModelOutOfMemory("encoder.safetensors does not fit")
        with mock.patch.object(errors, "card_use", lambda _device: (22_000_000_000, 24_000_000_000)):
            said = [errors.error_info(e) for e in (raw, ours)]
            host = errors.error_info(MemoryError("no host memory"))
        for info in said:
            self.assertEqual(info.kind, "out_of_memory")
            self.assertTrue(info.message.endswith("Other programs are using 22.0 GB of the card's 24.0 GB"), info.message)
            self.assertIn("Close the other program", info.hint)
        self.assertTrue(said[0].message.startswith("The graphics card is out of memory"))
        self.assertTrue(said[1].message.startswith("encoder.safetensors does not fit"))
        self.assertIn("Tried to allocate 20.00 MiB", said[0].detail)  # PyTorch's own words stay in the details
        self.assertEqual((host.message, host.hint), ("no host memory", errors.HINTS["out_of_memory"]))
        with mock.patch.object(errors, "card_use", lambda _device: (2_000_000_000, 24_000_000_000)):
            self.assertTrue(errors.error_info(raw).message.startswith("CUDA out of memory"))


class Loading(unittest.TestCase):
    """What a task is told while its models are read and moved, for every loader in one place."""

    def test_reading_and_moving_are_said_and_a_model_that_is_there_says_nothing(self):
        m = ModelManager(torch, backend=SimulatedBackend(1 << 30))
        said: list[bool] = []
        with m.reporting(said.append):
            entry = m.get("net", load=lambda: torch.nn.Linear(64, 64))
            self.assertEqual(said, [True, False])
            del said[:]
            with m.use(entry):
                pass
            self.assertEqual(said, [True, False], "to the card")
            del said[:]
            with m.use(entry):
                pass
            self.assertEqual(said, [], "it is there already")
        m.get("other", load=lambda: torch.nn.Linear(4, 4))
        self.assertEqual(said, [], "nobody listens any more")

    def test_loads_inside_a_load_are_one_and_a_failed_one_ends_it(self):
        m = ModelManager(torch, backend=SimulatedBackend(1 << 30))
        said: list[bool] = []

        def both() -> torch.nn.Module:
            m.get("part", load=lambda: torch.nn.Linear(4, 4))
            raise OSError("broken file")

        with m.reporting(said.append):
            with self.assertRaises(OSError):
                m.get("net", load=both)
        self.assertEqual(said, [True, False])

    def test_another_thread_says_nothing(self):
        m = ModelManager(torch, backend=SimulatedBackend(1 << 30))
        said: list[bool] = []
        with m.reporting(said.append):
            t = threading.Thread(target=lambda: m.get("net", load=lambda: torch.nn.Linear(4, 4)))
            t.start()
            t.join()
        self.assertEqual(said, [])


class ModuleDevice(unittest.TestCase):
    card = torch.device("cuda", 0)

    def test_a_streamed_model_runs_where_it_is_streamed_to(self):
        holder = torch.nn.Module()
        holder.net, card = Net(), self.card
        self.assertEqual(g.module_device(holder), torch.device("cpu"))
        s = offload.install(torch, holder, "cpu", available=0)
        s.remove()
        self.assertFalse(is_streamed(holder.net))
        mark_streamed(holder, card)  # every weight is on the CPU: only the streamer knows
        self.assertEqual([g.module_device(m) for m in (holder, holder.net, holder.net.layers)], [card] * 3)
        self.assertTrue(is_streamed(holder.net))
        mark_streamed(holder, None)
        self.assertEqual(g.module_device(holder.net), torch.device("cpu"))

    def test_tensors_without_data_do_not_count(self):
        with torch.device("meta"):
            net = Net()
        self.assertEqual(g.module_device(net), torch.device("cpu"))
        self.assertEqual(g.module_device(torch.nn.Identity()), torch.device("cpu"))

    def test_a_layers_own_hooks_find_its_weights_on_the_card(self):
        net, seen = Net(), []
        layer = net.layers[1]
        waiting = layer.weight.data_ptr()
        layer.register_forward_pre_hook(lambda m, _a: seen.append(m.weight.data_ptr()))  # as weight norm, which makes the weight from its parts
        s = offload.install(torch, net, "cpu", available=0)
        with torch.inference_mode():
            net(torch.zeros(1, 256))
        s.remove()
        self.assertEqual(len(seen), 1)
        self.assertNotEqual(seen[0], waiting)

    def test_the_only_layer_of_a_held_encoder_is_streamed(self):
        holder = torch.nn.Module()  # a holder has no forward: hooks on it would never run
        holder.net = Net(layers=1)
        x = torch.randn(2, 256)
        with torch.inference_mode():
            want = holder.net(x)
            s = offload.install(torch, holder, "cpu", available=0)
            self.assertEqual([b.module for b in s.blocks], [holder.net.first, holder.net.second, holder.net.layers[0]])
            self.assertTrue(torch.equal(holder.net(x), want))
            self.assertEqual(s.stats["uploads"] > 0, True)
            s.remove()


class HeldCaches(unittest.TestCase):
    """The parsed LoRA files (graft_core.loras.files) stay in the worker between runs: the memory card counts them while they
    are held, and Unload All Models, Unload model for their key and Free VRAM release them."""

    KEY = "loras.files"

    def setUp(self):
        from graft_core.loras import files

        self.files = files
        files.release_files()
        self.addCleanup(files.release_files)
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        path = Path(self.dir.name) / "tiny.safetensors"
        save_file({"lora_down.weight": torch.zeros(8, 16), "lora_up.weight": torch.zeros(16, 8)}, str(path))
        self.path, self.size = path, 2 * 8 * 16 * 4

    def held(self, m: ModelManager) -> list:
        return [e for e in m.state().entries if e.key == self.KEY]

    def hold(self, m: ModelManager) -> None:
        self.files.read_lora(self.path, "tiny")
        (entry,) = self.held(m)
        self.assertEqual((entry.bytes, entry.tier, entry.pinned, entry.label), (self.size, "cpu", False, "Parsed LoRA files"))

    def test_the_memory_card_counts_the_parsed_files_while_they_are_held(self):
        m = ModelManager(None, 0)
        self.assertEqual(self.held(m), [])
        self.hold(m)
        self.assertEqual(m._ram_used(), self.size)
        self.files.read_lora(self.path, "tiny")  # a second read is a cache hit: counted once
        self.assertEqual(self.held(m)[0].bytes, self.size)

    def test_unload_all_models_releases_them(self):
        m = ModelManager(None, 0)
        self.hold(m)
        m.unload_all()
        self.assertEqual((self.held(m), self.files.held_bytes(), len(self.files._files)), ([], 0, 0))

    def test_free_vram_releases_them_in_every_mode(self):
        m = ModelManager(None, 0)
        for mode in ("offload", "unload", "trim"):
            self.hold(m)
            m.free_vram(mode, 1 << 20)
            self.assertEqual((self.held(m), len(self.files._files)), ([], 0), mode)

    def test_unload_model_for_their_key_releases_them_and_a_model_key_leaves_them(self):
        m = ModelManager(None, 0)
        self.hold(m)
        m.unload("some model")
        self.assertEqual(len(self.held(m)), 1)
        m.unload(self.KEY)
        self.assertEqual(self.held(m), [])

    def test_the_schedulers_trim_keeps_them(self):
        m = ModelManager(None, 0)
        self.hold(m)
        m.trim(1 << 40)
        self.assertEqual(len(self.held(m)), 1)

    def test_a_ram_budget_counts_them_and_drops_them_only_when_no_model_can_leave(self):
        m = ModelManager(None, 0, ram_budget_bytes=self.size // 2)
        self.hold(m)
        self.assertEqual(m._ram_used(), self.size)
        m._enforce_ram()
        self.assertEqual((self.held(m), m._ram_used()), ([], 0))

    def test_a_pickle_is_still_refused_and_a_failing_counter_does_not_break_the_picture(self):
        with self.assertRaises(self.files.LoraFileError):
            self.files.read_lora(Path(self.dir.name) / "x.ckpt", "bad")
        from graft.memory import hold_cache

        hold_cache("test.broken", "Broken", lambda: 1 // 0, lambda: None)
        self.addCleanup(lambda: hold_cache("test.broken", "Broken", lambda: 0, lambda: None))
        with self.assertLogs("graft.models", "ERROR"):
            self.assertEqual(self.held(ModelManager(None, 0)), [])


class Machine(unittest.TestCase):
    def test_ram_is_read(self):
        info = system.ram_info()
        self.assertGreater(info.total, 1 << 30)
        self.assertTrue(0 < info.free < info.total, f"{sys.platform}: {info}")


if __name__ == "__main__":
    gc.collect()
    unittest.main()
