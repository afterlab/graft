"""A model goes on working after every model command, streamed or whole: what the worker's loop moves between two runs, outside of the
inference mode that runs load and use models in, gives the same results afterwards.

The worker is a real process with its own loop; its card is the stand-in one (`FakeCuda`)."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import graft as g
import torch
from graft import manifest
from graft_core.loading.meta import assign_weights
from graft_core.loading.quant import CastLinear
from graft_core.loading.state_dict import open_state_dict
from graft_core.loras import apply, engine
from graft_core.loras.adapters import Adapter
from graft_core.loras.mapping import Placement, Planned
from graft_core.loras.targets import Target
from graft_core_dev.tiny.fake_cuda import CARD, FakeCuda
from graft_core_dev.tiny.writers import seeded, write_safetensors
from graft_worker import _protocol as p
from graft_worker.fakehost import FakeHost
from graft_worker.models import SimulatedBackend, backend, offload
from graft_worker.rollback import Registrations

GB = 10**9
DIM = 256
WIDTHS = [DIM * n for n in (4, 1, 1, 2, 1, 3, 1, 1, 4, 1, 2, 1)]  # blocks of several sizes: a smaller plan may keep others than before
ROOM = 16 * GB
STREAMS, FITS = int(12.5 * GB), 8 * GB
NODES = '''
import test_commands_between_runs as steps

@g.node(id="Step", title="Step", category="demo", inputs=[In("spec", "String")], outputs=[Out("said", "String")])
def step(ctx, *, spec):
    return {"said": steps.step(ctx, spec)}

def called(ctx, spec):
    return steps.step(ctx, spec)

@g.model_loader("acme.toy")
def toy(descriptor):
    return steps.toy(descriptor)
'''


# -- in the worker ---------------------------------------------------------------------------------------------------


class Block(torch.nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.a, self.b = torch.nn.Linear(DIM, width), torch.nn.Linear(width, DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.b(torch.nn.functional.gelu(self.a(x)))


class Net(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList(Block(w) for w in WIDTHS)
        self.out = torch.nn.LayerNorm(DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.out(x)


def shapes() -> dict[str, tuple[int, ...]]:
    with torch.device("meta"):
        return {name: tuple(t.shape) for name, t in Net().named_parameters()}


def lora(how: str) -> apply.Patch:
    """One on every weight, with a change of the first bias of each block."""
    gen, planned = torch.Generator().manual_seed(7), []
    for i, width in enumerate(WIDTHS):
        for n, (rows, cols) in {"a": (width, DIM), "b": (DIM, width)}.items():
            tensors = {"lora_down.weight": torch.randn(8, cols, generator=gen) * 0.02, "lora_up.weight": torch.randn(rows, 8, generator=gen) * 0.02}
            if n == "a":
                tensors["diff_b"] = torch.randn(rows, generator=gen) * 0.01
            planned.append(Planned(f"b{i}{n}", Adapter("lora", tensors), [Placement(Target("unet", f"blocks.{i}.{n}", (rows, cols)), None)]))
    return apply.Patch(("one", 1.0, how), planned, 1.0, how == "side", how == "bake")


PATCHES = {"none": [], "merged": [lora("auto")], "side": [lora("side")], "baked": [lora("bake")]}
FRESH: dict[tuple, torch.Tensor] = {}  # what a model that was just loaded gives, by its patches and the blocks that stay on the card

class Card(SimulatedBackend):
    """The stand-in card: whole models are moved to it tensor by tensor, as to a real one."""

    def to_device(self, module) -> None:
        offload.to_device(torch, module, CARD)

    def to_host(self, module) -> None:
        offload.to_host(torch, module)


def toy(d: dict) -> torch.nn.Module:
    """The network from its file, as loaders read it, as it is or with fp8 weights."""
    with torch.device("meta"):
        net = Net()
    assign_weights(net, open_state_dict(d["path"]), device="cpu")
    for block in net.blocks if d["fp8"] else ():
        for n in "ab":
            old = getattr(block, n)
            layer = CastLinear(old.in_features, old.out_features, True, compute_dtype=torch.float32)
            layer.weight = torch.nn.Parameter(old.weight.to(torch.float8_e4m3fn), requires_grad=False)
            layer.bias = torch.nn.Parameter(old.bias.detach().clone(), requires_grad=False)
            setattr(block, n, layer)
    return net.requires_grad_(False)


def step(ctx, spec: str) -> str:
    s = json.loads(spec)
    return json.dumps({"card": set_up, "run": run, "beside": beside, "blocks": blocks}[s.pop("do")](ctx, **s))


def set_up(ctx) -> None:
    """The stand-in card for the thread that runs steps and commands, and for the one of each prefetch."""
    gc.collect()
    gc.freeze()  # the many collections between runs need not look at what imports made
    m = ctx.models
    FakeCuda().__enter__()
    m.backend = Card(ROOM, CARD)
    m._available_ram = lambda: 1 << 40
    prefetch = m.prefetch

    def on_its_thread(*a) -> None:
        with FakeCuda():
            prefetch(*a)

    m.prefetch = on_its_thread


def run(ctx, d: dict, patches: str, activation: int, device: str | None = None, fail: bool = False) -> dict:
    """One call of the model: a digest of the result, whether a model that was just loaded gives the same with the same blocks on the card,
    and what stays there."""
    m, x = ctx.models, torch.randn(2, DIM, generator=torch.Generator().manual_seed(1))
    real = sum(4 * torch.Size(s).numel() for s in shapes().values()) / (4 if d["fp8"] else 1)
    m.group_offload_hook = partial(offload.install, nbytes=lambda t: int(t.numel() * t.element_size() * d["bytes"] / real))
    handle = g.ModelHandle(descriptor=d, key=d["key"], arch=d["arch"])
    with mock.patch.object(engine, "_patches", lambda _h, _c: PATCHES[patches]), engine.use_model(ctx, handle, device=device, activation=activation) as e:
        for _ in range(2):
            out = e.module(x.to(device or CARD)).to("cpu")
        if fail:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 64.00 MiB.")
    here = blocks(ctx)
    key = (patches, d["fp8"], str(here))
    if key not in FRESH:
        other, hooks = toy(d), None
        if here is not None:
            hooks = offload.install(torch, other, CARD, available=0)
            hooks._set_plan(here["resident"], here["slots"])
        else:
            offload.to_device(torch, other, CARD)
        apply.sync(other, {"unet": other}, PATCHES[patches], "other", hooks=hooks, host_copies=offload.host_copies)
        FRESH[key] = other(x.to(CARD)).to("cpu")
        if hooks is not None:
            hooks.remove()
    return {"out": hashlib.sha256(out.numpy().tobytes()).hexdigest(), "fresh": torch.equal(out, FRESH[key]), "blocks": here,
            "free": m.backend.free(m._gpu_used())}


def blocks(ctx) -> dict | None:
    """Which blocks of the model stay on the card and how many slots the others share; None when it does not stream."""
    hooks = next((e.hooks for e in ctx.models._entries.values() if e.key == "toy"), None)
    return None if hooks is None else {"resident": sorted(b.index for b in hooks.blocks if b.resident), "slots": len(hooks.dev_slots)}


def beside(ctx, size: int, workspace: int) -> None:
    """Another model's call, which takes its room from the ones that are idle."""
    other = ctx.models.get("beside", load=lambda: torch.nn.Linear(4, 4), bytes_hint=size, label="beside")
    ctx.models.make_way(other, workspace=workspace)
    with ctx.models.use(other, workspace=workspace):
        pass
    ctx.models.unload("beside")


# -- the host --------------------------------------------------------------------------------------------------------


class Commands(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(temp.cleanup)
        cls.dir = Path(temp.name)
        write_safetensors(cls.dir / "toy.safetensors", seeded(shapes(), 1))
        root = cls.dir / "acme_cmds"
        (root / "src" / "acme_cmds").mkdir(parents=True)
        (root / "src" / "acme_cmds" / "__init__.py").write_text("", encoding="utf-8")
        (root / "src" / "acme_cmds" / "nodes.py").write_text("import graft as g\nfrom graft import In, Out\n" + NODES, encoding="utf-8")
        (root / "pyproject.toml").write_text('[project]\nname = "acme_cmds"\nversion = "0.1.0"\n[tool.graft]\nname = "acme.cmds"\ntitle = "acme"\n'
                                             'modules = ["acme_cmds.nodes"]\n', encoding="utf-8")
        known = Registrations([temp.name])
        cls.addClassCleanup(known.restore, known.snapshot())
        manifest.build(root)
        built = json.loads((root / "graft-plugin.json").read_text(encoding="utf-8"))
        load_it = p.PluginLoad(name=built["name"], version=built["version"], root=str(root), manifest_hash=built["manifest_hash"],
                               interface_hash=manifest.interface_hash(built["nodes"]))
        paths = os.pathsep.join([str(Path(__file__).parent), *(f for f in sys.path if f)])
        cls.host = FakeHost(cls.dir, lambda _line: None, isolated=False, extra_env={"PYTHONPATH": paths, "PYTHONDONTWRITEBYTECODE": "1"})
        cls.addClassCleanup(cls.host.shutdown)
        dirs = p.WorkerDirs(temp=str(cls.dir / "t"), cache=str(cls.dir / "c"), outputs=str(cls.dir / "o"))
        settings = p.WorkerSettings(device_index=0, memory_mode="auto", attention="sdpa", deterministic=False, preview_method="none")
        cls.host.handshake(p.Init(worker_id="w", env_id="e", plugins=[load_it], settings=settings, dirs=dirs, path_map=[], shm_prefix="gt", log_level="info"))
        cls.task = 0
        cls.step("card")

    @classmethod
    def step(cls, do: str, *, call: bool = False, retry: bool = False, **spec) -> object:
        """One step in the worker, as a node of a run or (`call`) as a step of the assistant; the error's kind and message when it fails."""
        cls.task += 1
        text = json.dumps({"do": do, **spec})
        if call:
            end = cls.host.run_task(p.Call(task=cls.task, plugin="acme.cmds", entry="acme_cmds.nodes:called", params={"spec": text}, model_roots=[]), timeout=120)
            return json.loads(end.result) if isinstance(end, p.WorkerDone) else f"{end.error.kind}: {end.error.message}"
        end = cls.host.run_task(p.Execute(task=cls.task, job="j", node_path="n", node_type="acme.cmds@0.1/Step", entry="acme_cmds.nodes:step", want=["said"],
                                          hints=p.ExecHints(oom_retry=retry), inputs={"spec": p.ValueDesc(ty="String", repr=p.ValueReprInline(value=text))},
                                          preview=p.PreviewSpec(enabled=False, max_side=8, min_interval_ms=100)), timeout=120)
        return json.loads(end.outputs["said"].repr.value) if isinstance(end, p.WorkerResult) else f"{end.error.kind}: {end.error.message}"

    def command(self, cmd: object) -> None:
        type(self).task += 1
        self.host.send(p.HostModelCmd(cmd=cmd, req=self.task))
        while getattr(answer := self.host.next(timeout=60), "reply_to", None) != self.task:
            self.assertNotIsInstance(answer, p.WorkerReqError, getattr(answer, "error", None))
            self.assertIsNotNone(answer, "no answer")

    def commands(self, cmds: object) -> None:
        for cmd in cmds if isinstance(cmds, list) else [cmds]:
            self.command(cmd)

    def model(self, size: int, patches: str) -> dict:
        return {"key": "toy", "name": "toy", "arch": "no family", "loader": "acme.toy", "path": str(self.dir / "toy.safetensors"), "bytes": size,
                "fp8": patches == "baked"}

    def between(self, size: int, patches: str, act, *, prefetched: bool = False, call: bool = False) -> tuple[dict, dict]:
        """A run, `act(the run)`, two runs more, all of them as a fresh load gives them; the first run and the one after."""
        d = self.model(size, patches)
        once = partial(self.step, "run", d=d, patches=patches, activation=(4 if size == STREAMS else 1) * GB, call=call)
        self.command(p.ModelCmdUnloadAll())
        if prefetched:
            self.command(p.ModelCmdPrefetch(descriptor=d, tier="cpu"))
        first = once()
        self.assertIsInstance(first, dict, first)
        self.assertEqual(first["blocks"] is None, size == FITS)
        act(first)
        after = [once(), once()]
        for run in (first, *after):
            self.assertIsInstance(run, dict, run)
            self.assertTrue(run["fresh"])
            if patches != "baked":  # a bake is rounded, and only blocks that stay on the card are baked
                self.assertEqual(run["out"], first["out"])
        return first, after[0]

    def each(self, commands: dict, **how) -> None:
        for size in (STREAMS, FITS):
            for patches in PATCHES:
                for name, command in commands.items():
                    with self.subTest(name, streams=size == STREAMS, patches=patches):
                        self.between(size, patches, lambda first: self.commands(command(first, self.model(size, patches))), **how)

    TRIMS = {f"trim {part}": lambda first, d, part=part: p.ModelCmdTrimVram(target_free=int(first["free"] + part * d["bytes"])) for part in (0.02, 0.1, 0.3, 0.5)}

    def test_trim(self):
        self.each({**self.TRIMS, "trim all": lambda *_: p.ModelCmdTrimVram(target_free=ROOM)})

    def test_a_trim_brings_other_blocks_and_makes_other_slots(self):
        """The plans that the test above goes through: a smaller one is not a part of the one before."""
        came, slots = set(), set()
        for name, trim in self.TRIMS.items():
            def act(first, trim=trim):
                self.command(trim(first, self.model(STREAMS, "merged")))
                now = self.step("blocks")
                came.update(set(now["resident"]) - set(first["blocks"]["resident"]))
                slots.add(now["slots"] - first["blocks"]["slots"])

            self.between(STREAMS, "merged", act)
        self.assertTrue(came)
        self.assertGreater(len(slots), 1)

    def test_free_vram(self):
        self.each({"offload": lambda *_: p.ModelCmdFreeVram(mode="offload"), "unload": lambda *_: p.ModelCmdFreeVram(mode="unload"),
                   "trim": lambda first, d: p.ModelCmdFreeVram(mode="trim", target_free=int(first["free"] + 0.1 * d["bytes"]))})

    def test_unload_and_unload_all(self):
        self.each({"unload": lambda _f, d: p.ModelCmdUnload(key=d["key"]), "unload all": lambda *_: p.ModelCmdUnloadAll()})

    def test_offload_to_each_tier(self):
        """Back onto the card too: what comes to it outside of a run is used by the next."""
        to = lambda d, *tiers: [p.ModelCmdOffload(key=d["key"], tier=tier) for tier in tiers]  # noqa: E731
        self.each({" ".join(tiers): lambda _f, d, tiers=tiers: to(d, *tiers) for tiers in (("gpu",), ("cpu",), ("cpu", "gpu"), ("mmap", "gpu"))})

    def test_prefetch_to_each_tier(self):
        """On a thread of its own."""
        to = lambda d, tier: [p.ModelCmdOffload(key=d["key"], tier="cpu"), p.ModelCmdPrefetch(descriptor=d, tier=tier)]  # noqa: E731
        self.each({tier: lambda _f, d, tier=tier: to(d, tier) for tier in ("gpu", "cpu", "mmap")})

    def test_yield_card(self):
        """For a run, by a model of the assistant."""
        self.each({"to RAM": lambda *_: p.ModelCmdYieldCard(keep_ram=0), "to its file": lambda *_: p.ModelCmdYieldCard(keep_ram=1 << 41)}, call=True)

    def test_a_model_that_a_prefetch_loaded(self):
        self.each({**self.TRIMS, "gpu": lambda _f, d: p.ModelCmdOffload(key=d["key"], tier="gpu"),
                   "cpu": lambda _f, d: p.ModelCmdOffload(key=d["key"], tier="cpu")}, prefetched=True)

    def test_several_commands_after_each_other(self):
        for size in (STREAMS, FITS):
            for patches in PATCHES:
                with self.subTest(streams=size == STREAMS, patches=patches):
                    def act(first, size=size, patches=patches):
                        d = self.model(size, patches)
                        for part in (0.03, 0.05, 0.3):
                            self.command(p.ModelCmdTrimVram(target_free=int(first["free"] + part * size)))
                        for tier in ("cpu", "gpu", "cpu", "gpu"):
                            self.command(p.ModelCmdOffload(key=d["key"], tier=tier))

                    self.between(size, patches, act)

    def test_what_left_the_card_runs_on_the_cpu(self):
        """With the patch that is merged in it: those weights were copied from the card."""
        commands = {"offload": lambda d: p.ModelCmdOffload(key=d["key"], tier="cpu"), "free": lambda _d: p.ModelCmdFreeVram(mode="offload"),
                    "trim": lambda _d: p.ModelCmdTrimVram(target_free=ROOM), "yield": lambda _d: p.ModelCmdYieldCard(keep_ram=0)}
        for size in (STREAMS, FITS):
            for patches in PATCHES:
                for name, command in commands.items():
                    with self.subTest(name, streams=size == STREAMS, patches=patches):
                        def act(first, d=self.model(size, patches), patches=patches, command=command, call=name == "yield"):
                            self.command(command(d))
                            run = self.step("run", d=d, patches=patches, activation=GB, device="cpu", call=call)
                            self.assertIsInstance(run, dict, run)
                            self.assertTrue(run["fresh"])

                        self.between(size, patches, act, call=name == "yield")

    def test_another_model_makes_its_way(self):
        for size in (STREAMS, FITS):
            for patches in PATCHES:
                for other, workspace in ((GB, 1), (GB, 5 * GB), (14 * GB, 1)):
                    with self.subTest(streams=size == STREAMS, patches=patches, other=other, workspace=workspace):
                        self.between(size, patches, lambda _f: self.assertIsNone(self.step("beside", size=other, workspace=workspace)))

    def test_out_of_memory_and_the_retry(self):
        """The retry takes models off the card before it runs."""
        for size in (STREAMS, FITS):
            for patches in PATCHES:
                with self.subTest(streams=size == STREAMS, patches=patches):
                    def act(first, size=size, patches=patches):
                        again = partial(self.step, "run", d=self.model(size, patches), patches=patches, activation=GB)
                        self.assertIn("out_of_memory", again(fail=True))
                        self.assertTrue(again()["fresh"])
                        retried = again(retry=True)
                        self.assertIsInstance(retried, dict, retried)
                        self.assertTrue(retried["fresh"])

                    self.between(size, patches, act)


class Moves(unittest.TestCase):
    def test_a_weight_changed_on_the_card_is_what_a_patch_puts_back(self):
        """A streamer that gives the block back outside of a run copies it to RAM, and the patch of the next run takes it from there."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp, FakeCuda():
            d = {"path": str(write_safetensors(Path(temp) / "toy.safetensors", seeded(shapes(), 1))), "fp8": False}
            x = torch.randn(2, DIM, generator=torch.Generator().manual_seed(1))
            with torch.inference_mode():
                net = toy(d)
                s = offload.install(torch, net, CARD, available=None)
                net.blocks[3].a.weight.add_(0.25)
                want = net(x.to(CARD)).to("cpu")
            s._set_plan([0], 2)
            with torch.inference_mode():
                apply.sync(net, {"unet": net}, PATCHES["merged"], "net", hooks=s, host_copies=offload.host_copies)
                net(x.to(CARD))
            s.remove()
            with torch.inference_mode():
                apply.sync(net, {"unet": net}, PATCHES["merged"], "net", host_copies=offload.host_copies)
                apply.sync(net, {"unet": net}, [], "net", host_copies=offload.host_copies)
                self.assertTrue(torch.equal(net(x), want))
            del net, s
            gc.collect()  # Windows does not delete a file that is still mapped

    def test_a_model_moved_as_one_piece(self):
        """One whose weights move themselves, or any on a card that is not CUDA."""
        with FakeCuda():
            with torch.inference_mode():
                net = torch.nn.Linear(4, 4).requires_grad_(False)
                x = torch.ones(1, 4)
                want = net(x)
            backend._move(net, CARD)
            backend._move(net, "cpu")
            with torch.inference_mode():
                self.assertTrue(torch.equal(net(x), want))
                net.weight.t()


if __name__ == "__main__":
    unittest.main()
