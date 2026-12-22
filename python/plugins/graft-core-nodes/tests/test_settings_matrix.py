"""No setting is ignored in silence: what every setting does on every family, run on tiny networks (`graft_core_dev.settings_matrix`).

The settings are read from the manifests and the families from the registry, so a new node or a new family fails here until it has an answer."""

from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path

import torch

from graft_core_dev import settings_matrix as matrix
from graft_core_dev.half import compute_in_full
from graft_core_dev.own_process import own_process
from graft_core_dev.tiny import chain, legacy

REPO = Path(__file__).resolve().parents[4]
MANIFESTS = sorted(REPO.glob("python/plugins/*/graft-plugin.json"))


def setUpModule() -> None:
    torch.set_num_threads(1)  # tiny networks: more threads only wait for each other, on a small runner for minutes
    compute_in_full()  # only this process: the file has one of its own
    chain.host_for(legacy.PLUGIN)  # the core pack first, as a worker loads it


def manifests() -> list[tuple[Path, dict]]:
    return [(path, json.loads(path.read_text(encoding="utf-8"))) for path in MANIFESTS]


def ports(node: dict, side: str, what: str) -> list[dict]:
    return [p for p in node.get(side, []) if str(p["ty"]).startswith(f"{what}<")]


def free(node: dict) -> bool:
    """The node takes any family: a type parameter that no family bounds and no model file decides."""
    params = node.get("type_params") or []
    return any((p["kind"].get("arch") or {}).get("bound") is None and not p.get("bind") for p in params)


class EverySettingHasAnAnswer(unittest.TestCase):
    def test_every_node_that_puts_a_setting_on_a_run_is_in_the_matrix(self):
        known = {*matrix.MODEL, *matrix.CONDITIONING, *matrix.ELSEWHERE}
        for path, manifest in manifests():
            for node in manifest["nodes"]:
                if free(node) and any(ports(node, "inputs", what) and ports(node, "outputs", what) for what in ("Model", "Conditioning")):
                    self.assertIn(node["id"], known, f"{path.parent.name}: add {node['id']} to graft_core_dev/settings_matrix.py")

    def test_every_family_is_in_the_matrix_or_samples_by_itself(self):
        from graft_core.family.registry import families

        known = {*matrix.FAMILIES, *matrix.OWN_SAMPLER, *matrix.NOT_DIFFUSION}
        roots = {a["id"] for _, m in manifests() for a in m["archs"] if a.get("latent") and not a.get("parent")}
        for arch in sorted(roots | {spec.arch for spec in families()}):
            if not arch.startswith("toy"):
                self.assertIn(arch, known, f"add {arch} to graft_core_dev/settings_matrix.py")

    def test_every_node_with_a_sampler_of_its_own_names_what_it_does_not_read(self):
        """A node that computes with a model of a family without the Sampler calls `unread_settings`, or runs the shared `sample`."""
        for path, manifest in manifests():
            functions = {}
            for file in (path.parent / "src").rglob("*.py"):
                tree = ast.parse(file.read_text(encoding="utf-8"))
                for fn in ast.walk(tree):
                    if isinstance(fn, ast.FunctionDef):
                        for mark in fn.decorator_list:
                            if isinstance(mark, ast.Call):
                                functions.update({k.value.value: (fn, tree) for k in mark.keywords if k.arg == "id" and isinstance(k.value, ast.Constant)})
            diffusion = {a["id"] for a in manifest["archs"]} & matrix.OWN_SAMPLER
            for node in manifest["nodes"]:
                takes = [p for p in ports(node, "inputs", "Model") if str(p["ty"])[6:-1].split(".")[0] in diffusion]
                if not takes or ports(node, "outputs", "Model") or node["id"] in DOES_NOT_SAMPLE:
                    continue
                self.assertIn(node["id"], functions)
                self.assertTrue(reaches(*functions[node["id"]], {"unread_settings"}), f"{node['id']} does not call unread_settings")


class Titles(unittest.TestCase):
    OF_A_FAMILY = {  # set by the family itself, not by a node the user wired
        "Qwen-Image Layered's schedule", "HuMo's text, picture and audio guidance", "InfiniteTalk's text and audio guidance",
        "The area or mask of a prompt", "Prompt schedule", "FLUX 3's schedule", "The MeanFlow schedule",
        "The CFG scale of an older loader", "SANA-Video 2.5's two-part guidance",
    }

    def test_a_warning_calls_a_setting_by_the_title_of_its_node(self):
        from graft_core.sampling.ext.guiders.methods import HOOKS

        shown = {node["title"] for _, manifest in manifests() for node in manifest["nodes"]}
        named = [(title, "methods.HOOKS") for _, title in HOOKS.values()]
        for path in MANIFESTS:
            for file in (path.parent / "src").rglob("*.py"):
                for call in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
                    name = getattr(call.func, "attr", getattr(call.func, "id", "")) if isinstance(call, ast.Call) else ""
                    if name in ("register_hook", "register_extension"):
                        named += [(k.value.value, file.name) for k in call.keywords if k.arg == "title" and isinstance(k.value, ast.Constant)]
                    elif name == "note" and len(call.args) > 2 and isinstance(call.args[2], ast.Constant):
                        named.append((call.args[2].value, file.name))
        self.assertGreater(len(named), 25)
        for title, where in named:
            for part in title.split(" / "):
                with self.subTest(title=part, file=where):
                    self.assertIn(part, shown | self.OF_A_FAMILY)


DOES_NOT_SAMPLE = {"AceStepAudioToCodes"}  # runs the model's tokenizer on a recording


def reaches(fn: ast.FunctionDef, tree: ast.Module, names: set[str]) -> bool:
    """Whether `fn`, or a function of its module that it calls, calls one of `names`."""
    local = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    seen, todo = set(), [fn]
    while todo:
        for call in ast.walk(todo.pop()):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
                if call.func.id in names:
                    return True
                if call.func.id in local and call.func.id not in seen:
                    seen.add(call.func.id)
                    todo.append(local[call.func.id])
    return False


class NothingIsSilent(unittest.TestCase):
    def test_every_setting_on_every_family_acts_warns_or_is_refused(self):
        for arch in matrix.FAMILIES:
            got = matrix.answers(arch)
            self.assertGreater(len(got), 30)
            for setting, (answer, text) in got.items():
                with self.subTest(family=arch, setting=setting):
                    self.assertIn(answer, ("ok", "speed", "unseen", "warned", "refused"), text)
                    if answer in ("warned", "refused"):
                        self.assertGreater(len(text.split()), 5, "the reason in words")


load_tests = own_process(__file__)

if __name__ == "__main__":
    unittest.main()
