"""What a node gives the network and the network does not read is named, on every family, once, and nothing else is."""

from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import graft as g
import torch

from graft_core import patches
from graft_core.sampling import extensions, run, settings
from graft_core_dev import settings_matrix as matrix
from graft_core_dev.half import compute_in_full
from graft_core_dev.own_process import own_process
from graft_core_dev.tiny import chain, legacy

REPO = Path(__file__).resolve().parents[4]
GIVEN: dict = {}  # what the hook of this file gives the network


class Gives:
    def kwargs(self, x_in, t, sigma, rows) -> dict:
        return dict(GIVEN)


class Guides:
    """One more pass with an input of its own."""

    def guide(self, step):
        return step.guided + (step.cond - step.predict(step.positive, dict(GIVEN)))


def setUpModule() -> None:
    torch.set_num_threads(1)
    compute_in_full()  # only this process: the file has one of its own
    chain.host_for(legacy.PLUGIN)  # the core pack first, as a worker loads it
    extensions.register_hook("test_unread.gives", lambda info, params: Gives(), title="Stray input")
    extensions.register_hook("test_unread.guides", lambda info, params: Guides(), title="Stray guider")


def value_of(case: matrix.Case, name: str):
    link = case.inputs[name]
    return case.host.value(case.values[link["$from"]] if isinstance(link, dict) else link)


def hooked(case: matrix.Case, hook: str) -> str:
    """The Sampler's result with the hook on the model."""
    model = value_of(case, "model")
    model = g.ModelHandle(descriptor=extensions.with_hook(model.descriptor, hook), key=model.key, arch=model.arch)
    return case.sample(model=case.host.resident(model, f"Model<{model.arch}>"))


def marked(case: matrix.Case, title: str, extras: dict, *keys: str) -> str:
    """The Sampler's result with the inputs of a node on both prompts."""
    inputs = {}
    for side in ("positive", "negative"):
        value = value_of(case, side)
        entries = [settings.with_inputs(e, title, extras, *keys) for e in value.entries]
        inputs[side] = case.host.resident(g.ConditioningValue(value.arch, entries), f"Conditioning<{value.arch}>")
    return case.sample(**inputs)


class EveryFamily(unittest.TestCase):
    def test_what_the_network_does_not_read_is_named_once_and_changes_nothing(self):
        for arch in matrix.FAMILIES:
            used: list = []

            def seen(*a, _make=run.adapter_for, **kw):
                used.append(_make(*a, **kw))
                return used[-1]

            with matrix.case(arch) as case, matrix.warnings() as told, mock.patch.object(run, "adapter_for", seen), mock.patch.dict(GIVEN, stray=1):
                plain = case.sample()
                usual = set(told)  # the CFG a distilled model is given here
                for adapter in used:
                    self.assertIsNotNone(getattr(adapter, "reads", None), f"{type(adapter).__name__}: say in `reads` which inputs of other nodes "
                                                                          "the network reads (graft_core.family.registry.NetworkAdapter)")
                for what, sample, title in (("extension", lambda: hooked(case, "test_unread.gives"), "Stray input did nothing in this run"),
                                            ("guider", lambda: hooked(case, "test_unread.guides"), "Stray guider had only a part of its effect"),
                                            ("node", lambda: marked(case, "A node", {"stray": [1]}), "A node did nothing in this run")):
                    with self.subTest(family=arch, given_by=what):
                        told.clear()
                        result = sample()
                        if what != "guider":  # its pass has one prompt, which a batch of two rounds otherwise
                            self.assertEqual(result, plain)
                        said = [t for t in told if t not in usual]
                        self.assertEqual([t.startswith(title) for t in said], [True], said)
                        self.assertIn("does not read", said[0])
                with self.subTest(family=arch, given_by="a node whose input is read"):
                    told.clear()
                    read = next(iter(used[0].reads), None)
                    if read is not None:
                        marked(case, "A node", {}, read)
                        self.assertEqual([t for t in told if t not in usual], [])


class Nodes(unittest.TestCase):
    def test_the_start_picture_on_a_text_to_video_model(self):
        with matrix.case("wan21") as case, matrix.warnings() as told:
            plain = case.sample()
            self.assertEqual(marked(case, "Wan image to video", {"wan_concat": torch.zeros(1, 20, 2, 8, 8)}), plain)
            self.assertEqual(len(told), 1, told)
            self.assertIn("Wan image to video did nothing in this run: this Wan 2.1 model does not read what it adds to the prompts", told[0])

    def test_a_wan_network_reads_what_its_own_node_gives(self):
        """The variants that the settings matrix has no family for; on the plain network each of these nodes is named."""
        from graft_core.families.wan.adapter import WanAdapter
        from graft_core.families.wan.network import WanConfig, WanModel
        from graft_core_dev.streamed_cases import WAN, FunConfig, FunWanModel, ScailConfig, ScailModel, VaceConfig, VaceWanModel

        with torch.device("meta"):
            networks = {"wan_fun": FunWanModel(FunConfig(**WAN, in_dim=52, ref_dim=16, camera_dim=24)), "wan_scail": ScailModel(ScailConfig(**{**WAN, "in_dim": 20})),
                        "wan_vace": VaceWanModel(WanConfig(**WAN), VaceConfig(WanConfig(**WAN), (0, 1)))}
            plain = WanModel(WanConfig(**WAN))
        for key, module in networks.items():
            for net, expected in ((module, 0), (plain, 1)):
                with self.subTest(key=key, network=type(net).__name__):
                    said: list[str] = []
                    ledger = settings.Ledger(SimpleNamespace(log=SimpleNamespace(warning=lambda text, *a: said.append(text % a))))
                    ledger.networks.append(WanAdapter(net, torch.device("cpu"), {}))
                    ledger.report(None, [settings.with_inputs(g.CondEntry(cross_attn=None), "Its node", {key: 1})])
                    self.assertEqual(len(said), expected, said)

    def test_every_title_is_a_node_of_its_pack(self):
        """The nodes that give the network something say who they are with the title in the node list."""
        named = []
        for manifest in sorted(REPO.glob("python/plugins/*/graft-plugin.json")):
            titles = {n["title"] for n in json.loads(manifest.read_text(encoding="utf-8"))["nodes"]}
            for path in (manifest.parent / "src").rglob("*.py"):
                for call in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                    if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "with_inputs":
                        named.append(call.args[1].value)
                        self.assertIn(named[-1], titles, path.name)
        self.assertGreater(len(named), 10)


class TheLedger(unittest.TestCase):
    def ledger(self, *exts) -> tuple[settings.Ledger, list[str]]:
        said: list[str] = []
        ledger = settings.Ledger(SimpleNamespace(log=SimpleNamespace(warning=lambda text, *a: said.append(text % a))), "this model")
        for i, ext in enumerate(exts):
            ledger.add(ext, f"Setting {i}")
        ledger.called(exts)
        return ledger, said

    def test_an_input_that_is_read_is_not_named(self):
        ext, net = Gives(), SimpleNamespace(reads=("known",))
        for names, said_ in ((["known"], None), ([], None), (["known", "other"], "had only a part"), (["other"], "did nothing")):
            with self.subTest(given=names):
                ledger, said = self.ledger(ext)
                ledger.gave(ext, names, net)
                ledger.report(None)
                self.assertEqual([said_ in s for s in said] if said_ else said, [True] if said_ else [])

    def test_an_adapter_without_reads_stays_as_it_was(self):
        """A family of a plugin made for 0.1.0."""
        ext, net = Gives(), SimpleNamespace()
        ledger, said = self.ledger(ext)
        ledger.networks.append(net)
        ledger.gave(ext, ["anything"], net)
        ledger.report(None, [settings.with_inputs(g.CondEntry(cross_attn=None), "A node", {"x": 1})])
        self.assertEqual(said, [])

    def test_a_patch_may_have_read_it(self):
        ext, net = Gives(), SimpleNamespace(reads=())
        ledger, said = self.ledger(ext)
        detach = patches.attach("test.point", lambda hidden, ctx: hidden)
        try:
            ledger.gave(ext, ["anything"], net)
        finally:
            detach()
        ledger.report(None)
        self.assertEqual(said, [])

    def test_the_second_expert_may_read_it(self):
        ledger, said = self.ledger()
        ledger.networks += [SimpleNamespace(reads=()), SimpleNamespace(reads=("x",))]
        ledger.report(None, [settings.with_inputs(g.CondEntry(cross_attn=None), "A node", {"x": 1})])
        self.assertEqual(said, [])


load_tests = own_process(__file__)

if __name__ == "__main__":
    unittest.main()
